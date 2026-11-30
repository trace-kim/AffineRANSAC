# Workflow guided story (Korean, 3D): how it is built

`docs/tour/workflow-guided-story-ko.html` is a single offline page: a guided 3D tour of this repository's
measurement pipeline, in Korean. It follows the format of the user's reference tours
(`euv-guided-story-ko.html`, `transformer-guided-story-ko.html`): trunk chapters with one level of
"더 깊이 보기" (deep dive) branches that lead back to the beat that offered them.

## Build

```
node build.mjs <path to three.min.js r149> [out.html]
```

three.js is not kept in the repository. Take `build/three.min.js` from the `three@0.149.0` npm package; the build
checks its SHA-256. The build joins `parts/` in name order, syntax-checks the script, and refuses the page when:
a beat names an unknown director, view or emphasis; a beat has more than one `==key==` or an unclosed `**`; a deep
dive is offered more than once or nests; a DRAW or DATA entry or a source is unused; a step id has non-letters;
places and chapters do not pair one to one. It also writes a no-JavaScript text version into the page.

## Parts

| Part | What it holds |
|---|---|
| `10-css.html`, `15-markup.html` | Styles and the page skeleton (hero, card, note, dialogs) |
| `20-content.js` | `SOURCES`, `FLOWS` (which program runs which step), the chapters and their beats |
| `22-deep.js` | The deep dives, and `PARTS` (the nine plates and the chapter each opens) |
| `24-data.js` | The running example: 12 images, 475 contacts, the error model and every computed result |
| `30-scene.js` | The 3D model: nine plates stacked bottom (mask) to top (report), one per stage |
| `33-direct.js`, `36-apply.js` | What each beat animates, and applying that state to the model each frame |
| `38-camera.js` | Beat views, flights, picking |
| `40-pen.js`, `45-draw.js` | The small 2D figures in the notes (`pic:`) |
| `50-story.js` | The story engine (from the reference tour) and the value labels (`DATA`) |

## Rules this tour keeps

- Every claim about the pipeline comes from `docs/SPEC.md` and `docs/DECISIONS.md`; each step's `src` names them.
  The spec is the authority: if the code changes, update the tour from the spec, not the other way round.
- Every number on the model is from the invented running example in `24-data.js`, computed by the same steps as
  the pipeline (least-squares stitching with zero mean, per-stripe drift curves minus their common line, RANSAC
  with τ = 0.5 nm and adaptive sample count, least-squares refit, residuals). No value comes from the user's
  data, and the page says so (card notes and the "근거와 한계" dialog).
- Errors are drawn larger than life, by a fixed factor per plate (`KS`…`KW` in `30-scene.js`).
- Colours by meaning: design sky blue, SEM mint, error orange, outlier red, contact A gold, neighbouring images
  alternate yellow and pink.

## Checking a change

The page opens offline from disk. For automated checks (the Playwright browser tool does not open file://
pages), serve the folder over http and, in the console,
walk every beat with `lmStory.pick(id, k)`, `lmStory.advance(6)` and `lmStory.detail()`: `missing` (anchors),
`drawError` and `hidden` (labels that did not fit) should be empty. Check at 1440×860, 1280×720 and 390×844;
with `prefers-reduced-motion: reduce` the camera jumps, so a sweep takes seconds. On a phone the three stripe
labels of "나눠 찍기" do not all fit; one is dropped, as the engine is built to do.
