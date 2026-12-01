# Workflow guided story (Korean, 3D): how it is built

`docs/tour/workflow-guided-story-ko.html` is a single offline page: a guided 3D tour, in Korean, of how MaskReg
measures the registration error of a photomask from SEM images. It has the frame of the reference tours
(`euv-guided-story-ko.html`, `transformer-guided-story-ko.html`): trunk chapters with one level of "더 깊이 보기"
(deep dive) branches that lead back to the beat that offered them.

## History

- **v1** (2026-11-30, commit 4cd23a8). The user's verdict: only the 3D illustration is good; the way it explains the
  process, how it delivers it and its Korean are not understandable, even for an engineer who knows the process.
  Every chapter listed what the code does and never said what is in the way; three blocks of text competed with the
  model; words were coined from the English; several pictures did not show what their sentence said.
- **v2** (2026-11-30, commit ff956e2): rewritten from the storyboard up; the 3D look kept.
- **v3** (this one, 2026-12-01), after the user's review of v2. What was wrong, and what v3 does about it:
  - *The old name.* "AffineRANSAC" was the first name and no longer says what the program is. The page names
    MaskReg and nothing else (not in the title, the sources' labels, the dialogs or a command line).
  - *Methods told as steps.* The trunk had a drift chapter and a RANSAC chapter, while MaskReg calibrates with the
    moving-window affine. Those are methods of one step. See "Steps and methods" below.
  - *Deep dives that reused a picture.* The "not a contact" dive showed contact holes; the edge dive showed the same
    normals for several beats. Every beat of a dive now has a phase of the model of its own.
  - *The note too far from the picture.* The views are framed on the subject, so that the note stands against it
    (see "Delivery"); the motion plays again after a rest; words are pinned on the model where the motion is.
  - *Explanations that were not understood* (the stripes, the moving window "just moving"). The calibration plate
    shows the column lines bending, the stripes with the order they were taken in, a window's fitted affine as an
    outline pushed out of shape, the strip it corrects, and what one window across all stripes leaves.
  - *Numbers that read as measurements.* See "No result of the example in numbers" below.

## Audience and the way each chapter is told

A reader who does not know the workflow, typically a colleague in mask or metrology work. Each chapter says, in
this order: what is in the way, what the step does about it, what there is afterwards. The card shows the step's
input and result and, where the step can be done in several ways, those ways. Details of the code (parameter names,
defaults) are only behind "용어와 세부 사항" and in the deep dives.

Two contacts are followed: **A**, which two images share (stitching), and **B**, which the example makes far off
(it stands out on the mask at the start, in the differences, and in the result).

## Steps and methods

A plate of the 3D model, and so a trunk chapter, is a **step**: something that has to be done whatever the method
(acquire, contours and centres, overlaps, stitching, design, comparing with the design, coordinate calibration,
result). A **method** is one way of doing a step. The rules:

- The trunk tells a step with the method MaskReg uses by default, and says that it is the default ("기본 방법은 …").
- The step's other methods are named in the chapter's `methods` (shown in the card) and told in deep dives marked
  `method: true` (the button and the card then say 방법).
- Coordinate calibration is one step. MaskReg's method is the moving-window affine (a window across all stripes by
  default, per stripe as an option); the research app's is the drift curve per stripe followed by a global affine
  fitted with RANSAC. Both are drawn on the one calibration plate.
- No affine is fitted to the data before the drift step in any picture of the research method (the user's rule for
  the code holds for what the tour teaches too): a bend is shown against a straight rule, not against a fitted affine.

## No result of the example in numbers

Everything the model draws comes from the invented example in `18-data.js`. A result of it quoted in nm ("5.1 nm
became 0.1 nm") read as a measurement and as an accuracy the method reaches; a disclaimer beside the number was
not wanted either. So:

- No sentence, label or figure gives an error of the example in nm, and none compares "found" with "put in". The
  example only places the dots and arrows. `build.mjs` refuses a beat, brief or note with an nm figure that is not
  on its list of settings.
- Numbers that stay: settings and sizes of the program (τ = 0.5 nm, window 40 µm and step 5 µm, field 2.88 µm,
  pixel sizes, match distances), and counts of what is on the screen (images, the dots that agree with a RANSAC
  sample).
- What the example cannot show is said once, in the "근거와 한계" dialog: the picture is not a measurement, and the
  example holds only errors of the shape the methods assume, so it comes out clean.
- The result chapter says what calibration took away and what the map therefore shows, in place of a number.

## Delivery

- One idea per beat, at most one key phrase (`==…==`), one or two sentences (three short ones at most).
- **The note stands against its subject.** A view's box frames what the beat is about, with the part named by `at`
  on its east edge; plate views are turned only a little so that the images' east edge stands upright on the
  screen. A subject that moves during the beat (a window, a row) is not used as `at`: the note is placed once.
  Check with the walk below: the leader's length should stay well under 100 px, the overviews of the whole stack
  apart.
- **Motions play again.** `LOOPS` (20-content.js) gives the seconds a beat's motion takes; it rests and starts
  again, so a reader who read the sentence first still sees it. Not with reduced motion.
- **The view holds still enough.** The camera sways a little about the beat's view (`SWAY` in `38-camera.js`, 0.03
  rad to each side). The reference tour's sway was four times that and could drift twice as far to one side: over
  a beat it slid the subject under the note, or away from it.
- **Words on the model.** `look` pins short captions where the motion is; a caption may be given the seconds
  between which it shows (`① …`, `② …`), so that it names the stage of the motion the reader is looking at. A
  caption keeps the side it has while that side still fits, so one on a moving part does not jump back and forth;
  one on a window's middle strip is pinned at the strip's west end (`midW`), away from the note.
- The 3D model is the main illustration; a 2D figure (`pic`) only for what the model cannot show. A picture must
  show what its sentence says: when a beat is added or reworded, look at it in the browser.

## Build

```
node build.mjs <path to three.min.js r149> [out.html]
```

three.js is not kept in the repository. Take `build/three.min.js` from the `three@0.149.0` npm package; the build
checks its SHA-256. The build joins `parts/` in name order, syntax-checks the script, and refuses the page when:
a beat names an unknown director, view, emphasis or anchor; a beat has more than one `==key==` or an unclosed `**`;
a deep dive is offered more than once or nests; a DRAW or DATA entry or a source is unused; a step id has
non-letters; places and chapters do not pair one to one; a chapter's `io` is not `[in, out]` or `null`; a text
quotes an nm figure that is not a setting. It also writes a no-JavaScript text version into the page.

## Parts

| Part | What it holds |
|---|---|
| `10-css.html`, `15-markup.html` | Styles and the page skeleton (intro, card, note, dialogs) |
| `18-data.js` | The running example: 12 images, 475 contacts, the error model, the moving-window affine (across all stripes and per stripe), the drift step and RANSAC |
| `20-content.js` | `SOURCES`, `FLOWS` (the method each program uses per step), `LOOPS`, the chapters and their beats |
| `22-deep.js` | The deep dives, and `PARTS` (the eight plates and the chapter each opens) |
| `30-scene.js`, `31-scene.js` | The 3D model: eight plates stacked bottom (mask) to top (result), one per step |
| `33-direct.js`, `36-apply.js` | What each beat animates, and applying that state to the model each frame |
| `38-camera.js` | Beat views, flights, picking |
| `40-pen.js`, `45-draw.js` | The small 2D figures in the notes (`pic`) |
| `50-story.js` | The story engine (from the reference tour) and the labels on the model (`DATA`) |

`18-data.js`, `20-content.js` and `22-deep.js` are plain data and pure helpers: the build evaluates them together.

## Rules this tour keeps

- Every claim about the pipeline comes from `docs/SPEC.md` and `docs/DECISIONS.md`; each step's `src` names them.
  The spec is the authority: if the code changes, update the tour from the spec, not the other way round.
- Errors are drawn larger than life, by a fixed factor per plate (`KS`, `KREC`, `KA`, `KP`, `K7`, `KR` in
  `30-scene.js`).
- Colours by meaning: design sky blue, SEM mint, error orange, a hole far off red, contact A gold, neighbouring
  images alternate yellow and pink, the three stripes violet, sky and amber.

## Korean text rules

From `E:\RealProjects\BuildHTML\skills\explain-html\references\korean-writing.md` and the user's feedback on the
reference tours:

- -습니다 style; one or two sentences per beat (three short ones at most), each saying what the screen shows or why.
- Titles state the subject and the claim; no narrator phrases, no teaser contrasts.
- Terms engineers use, each introduced once (`**…**`) and then kept: 컨택홀, SEM 이미지, 스테이지, 스트라이프, 겹침
  영역, 스티칭, 설계 위치, 차이(SEM − 설계), 측정 오차, 레지스트레이션 오차, 좌표 보정, 드리프트, 아핀 변환, 이동 창
  아핀, 인라이어, 아웃라이어, 단계, 방법. Never 사진 (for an SEM image), 줄 (for a stripe), 문턱값, 컨택 alone, or a
  coined literal word.
- Three words are kept apart: 차이 (SEM − design as measured), 측정 오차 (what the measurement adds), 레지스트레이션
  오차 (what the pattern has; the result).
- One word for one thing: 쌍 for two points that are the same contact and 매칭 for finding them (never 짝, 짝짓기);
  들어맞는 for a contact inside RANSAC's tolerance (never 동의); 표본 for the three contacts RANSAC draws at once;
  밝은 띠 only for the bright rim of a pattern in the SEM image (the window is 창, an overlap is 겹침 영역, neither
  is a 띠); the graphs standing on the calibration plate are 그래프, not 벽; 열 is a column of contacts and is said
  so where it first appears.
- What a method assumes is written as its assumption ("…으로 봅니다", "…다고 보고"), not as a fact about the
  reader's data: that what neighbours share comes from the measurement, that the in-image distortion is the same in
  every image, that the bend of a row-mean curve is drift.
- What a step does is written as what it takes away, never as an outcome it reaches: "빼고 … 남깁니다", not
  "사라집니다"; "픽셀보다 잘게", not "훨씬 정밀합니다"; "거의 포개졌습니다", not "포개졌습니다".
- An analogy opens an idea and is tied to the real thing in the same or the next sentence (파노라마 사진 for
  stitching, 용수철 for least squares, 투명 필름 for the affine).

## Checking a change

The page opens offline from disk. For automated checks (the Playwright browser tool does not open file:// pages),
serve the folder over http and, in the console:

- walk every beat with `lmStory.pick(id, k)`, `lmStory.advance(seconds)` and `lmStory.detail()`: `missing`
  (anchors), `drawError` and `hidden` (labels that did not fit) should be empty, and `leaderLen` is how far the note
  is from its subject, in px. Sample each beat every half second for 30 s, not once: a caption on a moving part
  can hide, or change side (`data-side` of `.st-plabel`), only at some instants of the motion or of the sway, and
  the leader's end must never fall inside the note's box;
- `lmStory.freeze(true)` holds the model's clocks between frames, so that a screenshot taken after `advance` shows
  that instant (the motions otherwise run on while the picture is taken).

Add `?v=N` to the address after a rebuild: the browser otherwise shows the cached page. Look at beats at more than
one time of their motion, and at 1366 × 768 as well as 1920 × 1080. Check that the port is free before serving:
on Windows Python's `http.server` binds a port that another server already holds without an error, and the
browser then gets the other server's folder (a 404 for this page).
