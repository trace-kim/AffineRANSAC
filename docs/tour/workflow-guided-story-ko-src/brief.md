# Workflow guided story (Korean, 3D): how it is built

`docs/tour/workflow-guided-story-ko.html` is a single offline page: a guided 3D tour, in Korean, of how this
repository measures the registration error of a photomask from SEM images. It has the frame of the reference tours
(`euv-guided-story-ko.html`, `transformer-guided-story-ko.html`): trunk chapters with one level of "더 깊이 보기"
(deep dive) branches that lead back to the beat that offered them.

## History

- **v1** (2026-11-30, commit 4cd23a8). The user's verdict: only the 3D illustration is good; the way it explains the
  process, how it delivers it and its Korean are not understandable, even for an engineer who knows the process.
  What was wrong with it:
  - every chapter listed what the code does (parameters, defaults, file encodings) and never said what is in the
    way or why the step exists;
  - the side card repeated the note and carried a glossary box, so three blocks of text competed with the model;
  - words were coined from the English (사진, 줄, 걷어 내다, 어긋남의 지문), and sentences followed English order;
  - several pictures did not show what their sentence said (a contact seen twice was two small dots; a quarter of
    the points were red in RANSAC although "outliers are defects").
- **v2** (this one, 2026-11-30): rewritten from the storyboard up. The 3D look is kept; the story, the direction of
  every beat, the text, the card and the example are new.

## Audience and the way each chapter is told

A reader who does not know the workflow, typically a colleague in mask or metrology work. Each chapter says, in
this order: what is in the way, what the step does about it, what there is afterwards. The card shows the step's
input and result. Details of the code (parameter names, defaults) are only behind "용어와 세부 사항" and in the deep
dives.

Two contacts are followed: **A**, which two images share (stitching), and **B**, which the example makes 4.3 nm off
(the affine fit and the result). The example knows each hole's true error, so the result chapter can show that
taking the measurement's errors off gives back the errors put in; the recap shows how much of what the measurement
added is left after each step.

## Build

```
node build.mjs <path to three.min.js r149> [out.html]
```

three.js is not kept in the repository. Take `build/three.min.js` from the `three@0.149.0` npm package; the build
checks its SHA-256. The build joins `parts/` in name order, syntax-checks the script, and refuses the page when:
a beat names an unknown director, view or emphasis; a beat has more than one `==key==` or an unclosed `**`; a deep
dive is offered more than once or nests; a DRAW or DATA entry or a source is unused; a step id has non-letters;
places and chapters do not pair one to one; a chapter's `io` is not `[in, out]` or `null`. It also writes a
no-JavaScript text version into the page.

## Parts

| Part | What it holds |
|---|---|
| `10-css.html`, `15-markup.html` | Styles and the page skeleton (intro, card, note, dialogs) |
| `18-data.js` | The running example: 12 images, 475 contacts, the error model and every computed result (`NUM`, `REMAIN`, `SKIP` hold the numbers the sentences quote) |
| `20-content.js` | `SOURCES`, `FLOWS` (which program runs which step), the chapters and their beats |
| `22-deep.js` | The deep dives, and `PARTS` (the nine plates and the chapter each opens) |
| `30-scene.js` | The 3D model: nine plates stacked bottom (mask) to top (result), one per step |
| `33-direct.js`, `36-apply.js` | What each beat animates, and applying that state to the model each frame |
| `38-camera.js` | Beat views, flights, picking |
| `40-pen.js`, `45-draw.js` | The small 2D figures in the notes (`pic:`) |
| `50-story.js` | The story engine (from the reference tour) and the value labels (`DATA`) |

`18-data.js`, `20-content.js` and `22-deep.js` are plain data and pure helpers: the build evaluates them together,
so a sentence can quote a number of the example (`NUM.gap`, `vec(RES[IA], f2)`) instead of having it typed in.

## Rules this tour keeps

- Every claim about the pipeline comes from `docs/SPEC.md` and `docs/DECISIONS.md`; each step's `src` names them.
  The spec is the authority: if the code changes, update the tour from the spec, not the other way round.
- Every number on the model is from the invented example in `18-data.js`. It runs simplified versions of the steps
  the tour explains, in the repository's order: stitching by least squares with zero mean; for the drift, a
  stitching along the measurement order, a curve per stripe minus the line common to all stripes, then all overlaps
  stitched again; RANSAC with τ = 0.5 nm and the adaptive sample count; a least-squares refit; residuals. No value
  comes from the user's data, and the page says so (card notes and the "근거와 한계" dialog). The seed of the
  RANSAC samples was chosen so that the run is short and shows four cases (a middling sample, one that holds B, a
  better one, a good one).
- Errors are drawn larger than life, by a fixed factor per plate (`KS`, `KREC`, `KA`, `KP`, `K7`, `KR` in
  `30-scene.js`); each chapter's card names its factor.
- Colours by meaning: design sky blue, SEM mint, error orange, outlier red, contact A gold, neighbouring images
  alternate yellow and pink.
- The delivery follows the reference tours' rules: one idea per beat, at most one key phrase, the note beside the
  part it describes, the 3D model as the main illustration, a 2D figure only for what the model cannot show, a deep
  dive only for optional detail.

## Korean text rules

From `E:\RealProjects\BuildHTML\skills\explain-html\references\korean-writing.md` and the user's feedback on the
reference tours:

- -습니다 style; one or two sentences per beat (three short ones at most), each saying what the screen shows or why.
- Titles state the subject and the claim; no narrator phrases, no teaser contrasts.
- Terms engineers use, each introduced once (`**…**`) and then kept: 컨택홀, SEM 이미지, 스테이지, 스트라이프, 겹침
  영역, 스티칭, 설계 위치, 차이(SEM − 설계), 측정 오차, 레지스트레이션 오차, 드리프트, 아핀 변환, 인라이어,
  아웃라이어. Never 사진 (for an SEM image), 줄 (for a stripe), 문턱값, 컨택 alone, or a coined literal word.
- Three words are kept apart: 차이 (SEM − design as measured), 측정 오차 (what the measurement adds), 레지스트레이션
  오차 (what the pattern has; the result).
- An analogy opens an idea and is tied to the real thing in the same or the next sentence (파노라마 사진 for
  stitching, 용수철 for least squares, 투명 필름 for the affine fit).

## Checking a change

The page opens offline from disk. For automated checks (the Playwright browser tool does not open file:// pages),
serve the folder over http and, in the console, walk every beat with `lmStory.pick(id, k)`, `lmStory.advance(6)`
and `lmStory.detail()`: `missing` (anchors), `drawError` and `hidden` (labels that did not fit) should be empty.
Add `?v=N` to the address after a rebuild: the browser otherwise shows the cached page.
