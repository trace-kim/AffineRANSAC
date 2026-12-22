# Stitching by contours all at once, in islands: the proposal, and the brief for the session that builds it

**Status:** proposed to the user on 2026-12-22 and approved the same day ("Yes, that's what I meant. Go ahead with all of
it as you listed."); being built, D220. What the code does is in `docs/SPEC.md` (S5, *All at once, in islands*), not
here. A throwaway prototype (scratch, not in the repo) gave the numbers below, all on synthetic mosaics with a known
truth on the development PC: they show that the method does what is intended, not how the real images behave or how
long they take.

## The user's request (2026-12-22)

> "The GPU speedup we have for MaskReg stitching only gets about 2–3x, which isn't enough.
>
> I want a much bigger speedup using an all-at-once style approach on the GPU instead of placing images one by one. The
> catch, as I understand it: all-at-once can settle on the wrong solution. Say four images overlap. Instead of three
> fitting well and one clearly off, the fit shifts all four a little so the error comes out small. Come up with a method
> that gets the all-at-once speed without that failure.
>
> Keep it general, not tuned to my data. It has to run on a single GPU (not necessarily all four), and keep the current
> one-by-one placement as an option I can switch back to."

Read as: the new placement becomes the one the stitching by contours uses, today's stays as an option in a chooser. Taken
to mean the stitching by contours (S5, D156, D214) and, as the user said on 2026-12-17, everything that uses the same
search, so the design clips' stitching too; not the stitching of contacts (*fingerprint*, *image by image*), which does
not use this search. Also still valid from 2026-12-17: one GPU or any number of them, and a path without a GPU.

## Why plain all-at-once goes wrong

Four images in a square, a pattern that repeats every 120 nm, one overlap that reads the wrong repeat. Two things
together make the failure the user describes:

1. **Each overlap hands in one reading only.** Once the wrong repeat is handed in, nothing later can know that the
   overlap would have fitted just as well 120 nm further on.
2. **Least squares prefers four small errors to one big one.** The 120 nm are split: each of the four overlaps ends up
   30 nm off, and no image stands out.

The method takes away both.

## The method

What is reused is named as in the spec (S5, *Stitching by contours*). An "overlap" is one pair of overlapping images, a
"border" all overlaps between two groups of images, a "spread" one standard deviation.

1. **Every shift of every overlap, all at once** (GPU, in batches). The measure is today's (`mismatch`: 8 facing
   sectors, gate 3 px, whole numbers), from single-precision FFTs whose results are rounded to the whole numbers they
   must be. Largest rounding error seen: 0.03 at 1 edge point per px, 0.125 at 4, where 0.5 would be a mistake. The
   build checks it per batch and repeats a batch above 0.25 in double precision. Two changes: a point landing within two
   gates of the neighbour's border is not counted (its partner may lie outside, as `exact_fits` has it), and a shift needs
   a quarter of the points of a *typical* shift, not of the busiest (a corner overlap's true shift was lost that way).
2. **Each overlap hands in the list of all separate places where it fits**, not one reading. Candidates: the local lowest
   shifts that fit better than half-way (in the logarithm) between the best and a typical shift, and all within 3 spreads
   of the best, half a pixel of rounding allowed for (`bin² / 2`). Each is first moved to where it fits exactly (two
   passes), those that come to the same place are one. An overlap where more than half of all shifts fit says nothing.
3. **How sure a place is, comes from the overlap itself.** Two places are compared only on the edge points both can
   compare, block by block along the overlap (blocks of 128 px): how much worse one fits, against how much that varies
   from block to block. So distortion and noise count as they are in the image, nothing is assumed about them.
   Neighbouring blocks may say the same thing twice (a smooth distortion does that): their products enter the spread
   (Bartlett weights, two blocks far). Few blocks know their spread badly: Student's t turned into spreads. A difference
   below 1 % of the misfit is no evidence.
4. **Islands.** Every image starts as an island; the surest borders are joined first, all over the mosaic at the same
   time. For a border, every overlap in it says of every place on any of their lists by how many spreads it fits worse
   there (7 at most: no overlap has a veto over all others), with a few nm of its own freedom (6 px, for distortion).
   These votes are added with their signs, as independent tests are (Stouffer, weight = root of the number of blocks),
   so what chance adds in one overlap another takes away. To that comes the stage's word: the distance from where the
   stage puts the border, against the stage's own typical error, which is taken from the overlaps that leave one place
   only (worth 5 spreads at most, so that clear edges beat a stage that jumped). The lowest sum is taken; its lead over
   the next best place is how sure the join is. Weak joins wait, because their border may still grow.
5. **Every image is asked again,** against all its neighbours together, and moves if it clearly fits better elsewhere.
6. **Fine positions, all solved together, once.** Every overlap is lined up exactly from its own place (`lined_up`), then
   one solve for all images: first the smallest *sum of distances* (one big misfit costs no more than several small ones,
   so it stays where it is instead of being shared out), then least squares in which an overlap off by more than three
   times the usual loses weight by the square of it, and an image most of whose overlaps disagree is not followed by its
   neighbours. A direction nothing measures (along straight lines) stays where step 4 put it, as today.
7. **What is reported.** An image whose edges fit nowhere is left out and named. An image placed with a lead of less than
   3 spreads (or on the smaller side of such a join) is named as doubtful. An overlap that ends on none of its own places
   is named and has no say in the solve.

Steps 4 to 6 (the solve) need no GPU: 0.01 to 0.3 s for 64 images.

**What went wrong on the way** (so that it is not repeated): comparing average misfits over different sets of edges
(less overlap holds less distortion and looks better); comparing places at whole pixels; adding up squared votes instead of
signed ones (chance piles up along long borders); comparing an overlap's best place with itself (rounding divided by
rounding: up to 4 spreads of nonsense; the 1 % floor is for that); the solve started from least squares (a stretched
image then pulls its neighbours along).

## Checked: is every image where it belongs?

Random mosaics never used while the method was made (seeds from 1001), 4 to 25 images of 1920 px, 10 % overlap, window
±160 nm, repeats every 120 nm, edge noise 0.4 nm. "Wrong" is more than 3 nm off (20 nm where the images are distorted,
which leaves a few nm undefined; whole repeats are what counts there). The deliberately spoilt image is not counted.

| Mosaics | images | all at once, in islands | today, one by one | one reading each, least squares |
|---|---|---|---|---|
| 20 squares of 4, hole array, stage ±45 nm, holes 0.3 nm off their places | 80 | 0 | 3 | 25 |
| 6 of 25, the same | 150 | 0 | 2 | 129 |
| 6 of 16, the same, one image 3 nm too wide | 90 | 0 | 2 | 81 |
| 6 of 16, the same, one image showing something else (left out and named all 6 times) | 90 | 0 | 22 | 77 |
| 6 of 25, the same, stage ±20 nm and a drift of 12 nm an image that adds up | 150 | 0 | 29 | 139 |
| 6 of 16, holes all alike, stage ±20 nm | 96 | 0 | 38 | 2 |
| 6 of 25, holes 0.3 nm off, stage ±45 nm, every image distorted by 1 nm (rms, up to third order) | 150 | 0 | 103 | 96 |
| 6 of 16, holes all alike, stage ±20 nm, distorted | 96 | 2, both named | 55 | 3 |
| 6 of 16, holes 1 nm off, stage ±45 nm, distorted | 96 | 0 | 6 | 37 |
| 6 of 16, random round shapes, stage ±70 nm | 96 | 0 | 0 | 2 |
| 6 of 16, random round shapes, one image 3 nm too wide | 90 | 0 (others within 0.03 nm) | 0 (within 2.2 nm) | 0 (within 1.2 nm) |
| 6 of 16, random round shapes, distorted | 96 | 0 | 0 | 0 |
| 6 of 16, rough straight lines (judged across them) | 96 | 0 | 0 | 0 |
| **together** | **1376** | **2** | **260** | **591** |

Holes all alike with a stage off by up to 45 nm (6 of 16) cannot be known by anybody: 40 of 96 a repeat off (today 44), and
95 of the 96 images are named as doubtful.

Right images named as doubtful all the same: 64 of 150 in the distorted mosaics with ±45 nm, 17 of 94 in the distorted
ones with holes all alike, 2 of 96 in the undistorted ones with holes all alike, none in the others.

## Measured: the time

The placement alone, on this PC's one GPU (RTX 4060 Ti, 16 GB; the prototype held to 6 GB, to 1.5 GB in the checks above).
Every image right in all of them, by both ways.

| Mosaic | today, one GPU (two runs) | all at once, one GPU (best of 3) |
|---|---|---|
| 64 images, round shapes | 8.5 / 9.6 s | 1.10 s |
| 64, hole array, holes 1 nm off | 5.5 / 6.1 s | 0.79 s |
| 64, rough lines | 3.3 / 3.8 s | 0.51 s |
| 64, hole array, 0.3 nm off, stage ±45 nm | 6.4 / 6.3 s | 0.83 s |
| 16, round shapes, 4 edge points per px | 3.1 / 3.5 s | 0.25 s |
| 36, hole array, 4 edge points per px, stage ±45 nm | 8.2 / 12.8 s | 0.77 s |
| 256, round shapes | 38.2 / 38.5 s | 3.12 s |

So 6 to 12 times faster than today's version on the same single GPU. The time grows in proportion to the images. Most of it
is step 1 (0.50 of 0.79 s, 2.20 of 3.12 s), whose cost follows the grid cells and the facing sectors in use, not what
the images show: 3.4 ns a cell here with all eight. For the user's 78-image run of 2026-12-16 (382 million cells, all
eight) that step would take about 1.3 s on this GPU (worked out in proportion). The other steps depend on the images.
Step 1 splits over several GPUs, overlap by overlap; not measured, this PC has one. Without a GPU: not measured.

**The most a whole run can gain.** In that run (before D214, with the design comparison) the two stitchings took 351 of
585 s (289.4 images, 61.4 clips). With both at zero 234 s stay: at most 2.5 times faster than that run as a whole. The
largest of what stays is placing every image on its design (130.4 s for 78 fine alignments, no searches), which could run
for all images at once on the GPU as in step 6: a next step, not part of this one.

## What it cannot do

- A repeating pattern whose repeats are all alike, with a stage off by about half a repeat: nothing in the images tells.
  An image is then whole repeats off or right, never shifted by a part of one, and nearly always named (39 of 40).
- A true shift outside `max_match_nm` is not found, as today; the image is named (seen on one drift mosaic).
- Repeats closer than about 12 px (18 nm at 1.5 nm a pixel) are not kept apart reliably: positions within 6 px count as
  one, and each overlap has 6 px of freedom of its own. Worked out, not tried.

## To build, one commit each

1. Steps 1 to 3, on the GPU in batches sized to its free memory, and on the CPU's threads without one.
   **The same placement on the CPU and on any number of GPUs, bit for bit, as D214 promises** (*Placement fingerprint*):
   the sums of steps 2, 3 and 6 in whole numbers (the prototype's added floats in whatever order the GPU took them, which
   changed the last digits), no fused multiply-add on either side; the solve in float64 on the CPU.
2. Steps 4, 5 and the solve of 6.
3. The chooser: *all at once* (used from then on) or *one image after the other* (today's code, untouched); the log
   lines of 7, the per-image lines and the Stitching tab told per image and per overlap; `ANALYSIS` raised, version test,
   `CHANGELOG.md`, spec S5, a decision row.
4. The design clips' stitching the same way.
5. The fault below, in the one-by-one placement and in the placing of an image on its design: its own commit, because it
   changes the results of runs that switch back too.

To check on the real data then: the same folder both ways, *Overlaps after the stitching* and the images named as doubtful
in both, and the stitching seconds.

## Found on the way: the one-by-one placement can drop the right repeat

Certain from the code: every shift is first tried at whole pixels, and only those within three spreads of the best are
compared exactly. A repeat that lies between two pixels looks worse there by up to half a pixel, which that first test does
not allow for (`contour_stitching.py`, `coarse_fit` in `choice`; the same in `contour_design.best_offset`; the coarse
level of D213 does allow for it). So the right repeat can be gone before the exact comparison, and the log then need not
say that several positions fit. Seen on synthetic arrays of identical holes, the stage good to 20 nm at a pitch of
120 nm: 78 of 192 images a whole pitch off; with `bin² / 2` allowed for, 1 of 192. Where the holes differ it changed
little. Not known whether it happens on the real images.

## What was found on 2026-12-17 (the question whether to go back to all at once)

The user: "I believe this was what used to be in the past. Check why this method has changed into one after the other and
whether going back to this method will break anything."

- **History:** all at once is how contacts were stitched from the start and still are by default (*all overlaps*,
  D21/D24). Contacts got the placement one image after the other on the user's findings: one image a contact row off
  (D75, 2026-10-15); 80 images of a 50 nm grid "Stitching OK" yet clearly off (D133, 2026-10-26: each overlap sees its
  offset only up to whole pitches, the solve splits the difference); fingerprint (D144, 2026-10-28: each overlap on its
  own was tried first, the solve put images 44 nm off). The stitching by contours never had it: one image after the
  other from its first version (D156, 2026-11-16), chosen then, not asked.
- **Checked then** (synthetic): nothing repeats or the repeats differ clearly: the same placement both ways. Holes that
  differ about as much as the noise, 64 images: on their own 113 of 210 overlaps cannot tell the repeats apart, 9 take a
  wrong one, 31 of 64 images off by more than 3 nm after the solve. Holes all alike: 15 of 16 images off by part of a
  pitch. Along straight lines what the roughness finds needs a rule of its own in the solve (here: step 6).
- The two ways explained with pictures on one square of four images: `2026-12-17-all-overlaps-vs-one-after-the-other.html`.

## What others do

- BigStitcher (light-sheet microscopy, page read): solves all positions together, "removing the worst link in the network
  until the average error of the tiles falls below certain thresholds". It repairs cause 2, one shift per pair keeps
  cause 1. <https://imagej.net/plugins/bigstitcher/global-optimization>
- IBM, TEM/STEM mosaics of semiconductor samples (ISTFA 2013, abstract read): "allows one to reach a global optimal
  configuration of each image tile so that both missing and false-positive correspondences can be tolerated". The nearest to
  this case.
  <https://research.ibm.com/publications/automatic-registering-and-stitching-of-temstem-image-mosaics>
- TranSync (NeurIPS 2017, only the search result's summary read): positions from pairwise differences by least squares repeated with the worst left out.
  <https://papers.nips.cc/paper/6744-translation-synchronization-via-truncated-least-squares>
- Chen & Candès (only the search result's summary read): discrete positions from pairwise differences, several candidates weighed together.
  <https://arxiv.org/abs/1609.05820>
- Khoonkari, PhD thesis, McMaster 2023 (only the search result's summary read): semiconductor SEM mosaics, features "highly repetitive",
  small overlaps. <https://macsphere.mcmaster.ca/handle/11375/28872>
