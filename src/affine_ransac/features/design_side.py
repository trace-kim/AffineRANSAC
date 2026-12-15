"""The inner side of every white band, from the image's own design clip (docs/SPEC.md S2, D199).

With detection band, the regions of the threshold mask are everything that is not band: the inside of every pattern
and the background between the patterns. So each band gives two contours, its inner and its outer side, and where
the bands of close neighbours touch, the background between them is cut off and its outline runs round several
patterns. The band comes from the edge effect, at every edge whichever side is the pattern, and a pattern's inside can
have the background's grey: where a pattern is cut by the image edge, nothing in the image says which side of its band
is the inside. The image's own design clip says it:

- design_shift(): the clip placed on the image: the shift (whole pixels of the image, up to search_px each way) at
  which most of the clip's outline lies on the white band (cv2.matchTemplate). The band lies on the design's edges
  whichever side the clip draws, so the shift needs no tone.
- region_cover(): how many pixels of each region of the mask the clip's drawn shapes cover there.
- inner_side(): the regions kept are those the drawn shapes cover more than half of; or, if the clip draws the area
  around the patterns (spec 4.1: some clips do), those they cover less than half of. Which of the two, the regions
  inside the image decide (a pattern's inside fenced in by its own band); an image without any takes the drawn shapes
  as the patterns.

Shapes are given as rings in the pixel frame of the image as loaded (not upscaled): a shape's outline, then the
outline of each hole in it. Pixel frame: (x, y) = (column, row), y down, pixel centres at whole numbers (SPEC §3).
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np

from affine_ransac.features.contours import Contours

UNSURE = (1 / 3, 2 / 3)  # a region its shapes cover between these shares lies across a design edge: counted
ROWS_AT_ONCE = 1024      # region_cover counts the pixels this many rows at a time (memory)


@dataclass
class DesignSide:
    """How the inner side was chosen in one image (inner_side)."""
    shift_px: np.ndarray        # (2,) the clip's (x, y) moved by this lies on the image (px of the image, y down)
    on_band: float              # the share of the clip's outline on the white band there (NaN: the clip has none)
    reversed: bool              # the clip draws the area around the patterns: the regions in its holes are kept
    votes: tuple[int, int]      # regions inside the image that the drawn shapes cover more, less than half of
    kept: int                   # regions kept: the insides of the patterns
    dropped: int                # regions left out: the background
    unsure: int                 # regions (kept or not) the drawn shapes cover between a third and two thirds of
    left_out: Contours          # the contours of the regions left out, as detected (for the display)
    outlines: list[np.ndarray]  # the clip's rings placed on the image, px of the image (for the display)


def drawn_mask(shapes: list[list[np.ndarray]], shape: tuple[int, int], factor: int = 1,
               shift=(0.0, 0.0)) -> np.ndarray:
    """uint8 (rows, cols), 1 where the shapes (rings, px of the image) moved by shift lie, in an image `factor` times
    upscaled (features.contact.upscaled_image: its pixel (x, y) at ((x + 0.5) / f - 0.5, ...) of the image).
    Sub-pixel edges (4 fractional bits); a shape's holes stay empty."""
    mask = np.zeros(shape, np.uint8)
    for rings in shapes:
        cv2.fillPoly(mask, [np.round(((ring + shift + 0.5) * factor - 0.5) * 16).astype(np.int32)
                            for ring in rings], 1, shift=4)
    return mask


def design_shift(band: np.ndarray, drawn: np.ndarray, search_px: float) -> tuple[np.ndarray, float]:
    """Where the drawn shapes (drawn_mask, of the image) lie on the image: the shift (dx, dy), whole pixels within
    search_px each way, at which most of their outline lies on the white band (band: float32 of the image, 1 on the
    band), and the share of the outline on the band there. Only the outline more than the search from the image's
    edges is compared, so that every shift compares the same. Of shifts fitting equally (a repeating pattern), the
    smallest. No outline: shift 0, share NaN."""
    rows, cols = band.shape
    margin = int(min(search_px, min(rows, cols) // 4))
    outline = (drawn - cv2.erode(drawn, np.ones((3, 3), np.uint8))).astype(np.float32)  # the shapes' edge pixels
    template = outline[margin:rows - margin, margin:cols - margin]
    total = float(template.sum())
    if total == 0:
        return np.zeros(2), float("nan")
    scores = cv2.matchTemplate(band, template, cv2.TM_CCORR)  # (2 margin + 1)^2: outline pixels on the band
    best = float(scores.max())
    dy, dx = np.nonzero(scores >= best - 0.5)  # computed by Fourier transforms: equal counts differ by rounding
    nearest = np.argmin((dx - margin) ** 2 + (dy - margin) ** 2)
    return np.array([dx[nearest] - margin, dy[nearest] - margin], float), best / total


def region_cover(labels: np.ndarray, drawn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per region number (labels: int32 region numbers, 0: none), its pixels and how many of them drawn covers."""
    count = int(labels.max()) + 1
    pixels, covered = np.zeros(count, np.int64), np.zeros(count, np.int64)
    for top in range(0, labels.shape[0], ROWS_AT_ONCE):
        part = labels[top:top + ROWS_AT_ONCE]
        pixels += np.bincount(part.ravel(), minlength=count)
        covered += np.bincount(part[drawn[top:top + ROWS_AT_ONCE] > 0], minlength=count)
    return pixels, covered


def inner_side(contours: Contours, labels: np.ndarray, shapes: list[list[np.ndarray]], factor: int,
               search_px: float) -> tuple[Contours, DesignSide]:
    """The contours of the patterns' insides only (module docstring), and how they were chosen. contours, labels:
    detect_contours' result with detection band, on the image upscaled `factor` times (its region number 0 is the
    band); shapes: the image's drawn shapes as rings (px of the image as loaded); search_px: the largest shift of the
    clip, px of the image as loaded. The regions left out are counted in left_out["background"]. A clip without an
    outline (no shape, or one covering the whole field) cannot be placed: every region is kept, as without a clip,
    and on_band is NaN."""
    rows, cols = labels.shape[0] // factor, labels.shape[1] // factor
    band = (labels == 0).astype(np.uint8) * np.uint8(255)
    if factor > 1:  # the share of each pixel of the image that is band
        band = cv2.resize(band, (cols, rows), interpolation=cv2.INTER_AREA)
    shift, on_band = design_shift(band.astype(np.float32) / 255, drawn_mask(shapes, (rows, cols)), search_px)
    numbers, first = np.unique(contours.region, return_index=True)
    if np.isnan(on_band):
        none = only(contours, np.zeros(len(contours.points), bool))
        return contours, DesignSide(shift, on_band, False, (0, 0), len(numbers), 0, 0, none, [])
    pixels, covered = region_cover(labels, drawn_mask(shapes, labels.shape, factor, shift))
    share = covered[contours.region] / np.maximum(pixels[contours.region], 1)  # per contour, of its region
    share_of = dict(zip(numbers, share[first]))
    inside_image = [n for n in numbers if contours.closed[contours.region == n].all()]  # no point on the border
    votes = (sum(share_of[n] > 0.5 for n in inside_image), sum(share_of[n] < 0.5 for n in inside_image))
    reversed_ = votes[1] > votes[0]
    keep = share < 0.5 if reversed_ else share > 0.5
    kept_numbers = set(contours.region[keep].tolist())
    unsure = sum(UNSURE[0] < s < UNSURE[1] for s in share_of.values())
    left_out = dict(contours.left_out, background=len(numbers) - len(kept_numbers))
    side = DesignSide(shift, on_band, bool(reversed_), (int(votes[0]), int(votes[1])), len(kept_numbers),
                      len(numbers) - len(kept_numbers), int(unsure), only(contours, ~keep),
                      [ring + shift for rings in shapes for ring in rings])
    return replace(only(contours, keep), left_out=left_out), side


def only(contours: Contours, keep: np.ndarray) -> Contours:
    """The contours where keep (N,) bool is True, in the same order."""
    k = np.flatnonzero(keep)
    return replace(contours, points=[contours.points[i] for i in k], normals=[contours.normals[i] for i in k],
                   closed=contours.closed[k], region=contours.region[k])
