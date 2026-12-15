"""Steps S2–S5 for a set of tiles, built only from the library functions (docs/SPEC.md §5).

- process_tile(): load one SEM image, detect its contacts (Otsu, then edge refinement) and read
  its design contacts in the tone (normal / reversed) that matches the SEM contacts; tiles where
  neither tone matches are flagged (DesignContacts.ok).
- find_contacts(): the SEM contacts of one image (detection, contrast check, edge refinement), as process_tile and
  the release's contour diagnosis find them.
- find_lines(): the edges of the horizontal lines of one image, the same way (D153; so far only the contour diagnosis
  uses it).
- find_contours(): the contours of any pattern in one image, the same way (D155; the contour diagnosis, and the
  stitching by contours of contour_stitching.py, D156).
- stitch_design(): the same for the per-tile design files, which can be offset against each
  other (the same contact drawn at different positions in neighbouring .oas files).
- stitch_tiles(): match the contacts of every overlapping tile pair, fit each pair robustly
  (translation) and solve one translation correction per tile. Pairs that fail to match and
  tiles that cannot be stitched are reported (result fields, a warning), never dropped silently.
- stitch_tiles_affine(): one affine per tile instead, from the same pairs and tie contacts.
- tie_residuals(): how well the tie contacts agree after either stitching.
- placed_image_by_image(), stitch_image_by_image(): the stitching image by image (D133, D138, D139);
  placed_by_fingerprint(): its placement with each image's shift chosen by the residual of its pairs (D144).
- overlap_checks(): whether each overlap lines up at a placement, whatever paired its contacts (D137).

- tile_boxes_from_points(): tile centres and sizes for data without a metadata CSV (e.g. the
  pre-analysed contour CSVs): the bounding box of the contacts each tile reports.
- tile_stripes(), measurement_pairs(): the stripes of a serpentine scan and the pairs of images
  measured one after the other (stitch_tiles(only_pairs=...) stitches only those).
- measured_stripes(), measured_pairs(), stripe_groups(): the same from the measurement order, whichever way the
  stripes run (D192; MaskReg), and the groups of stripes lying side by side.

Tile data is passed as plain arguments (paths, nm values), not as metadata records, so this
module works with any metadata reader.
"""

import time
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from affine_ransac.features.contact import (BAND_MIN_SOLIDITY, DetectedContacts, contact_contrast, denoised_image,
                                            detect_contacts, flatten_background, in_image_pixels, keep_contacts,
                                            upscaled_image)
from affine_ransac.features.canny import CANNY, canny_edges, edge_contours
from affine_ransac.features.contours import (Contours, detect_contours, in_image_contours, refine_contours,
                                             smoothed_contours, without_noisy_edges)
from affine_ransac.features.design_side import inner_side
from affine_ransac.features.edges import RULES, refine_edges
from affine_ransac.features.lines import LineEdges, detect_lines, in_image_lines, refine_line_edges
from affine_ransac.geometry.frames import pixel_to_tile_nm, tile_nm_to_pixel
from affine_ransac.geometry.polygon import contact_sizes, polygon_centroid
from affine_ransac.io.design import (contact_outlines, drawn_shapes, load_layout, read_contacts,
                                     read_contacts_tone_reversed)
from affine_ransac.io.sem_image import load_sem_image
from affine_ransac.matching import candidate_shifts, match_points_tree, match_with_shift
from affine_ransac.overlap import match_overlap, overlap_box, overlapping_pairs, points_in_box
from affine_ransac.overlap_fit import OverlapFit, fit_overlap
from affine_ransac.step_log import StepLog, timed
from affine_ransac.stitching import apply_correction, solve_tile_affines, solve_tile_rigid, solve_tile_shifts


REFINEMENTS = RULES + ("none",)  # process_tile refinement: an edge rule, or none (the detected contours, D124)


@dataclass
class DesignContacts:
    centers: np.ndarray     # (N, 2) design contact centres, tile-local nm
    reversed: bool          # True if read as tone reversed (holes = space between drawn shapes)
    match_fraction: float   # fraction of the SEM contacts that matched a design contact
    ok: bool                # False: neither tone matched well enough (flagged), or no .oas
    # SEM − design shift found by the tone check (tile-local, nm; NaN if nothing matched), and
    # whether other shifts matched equally well (tied, e.g. a fully periodic tile), in which case
    # the smallest was taken (matching.match_with_shift).
    shift_nm: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    ambiguous: bool = False


def matched_fraction(design: np.ndarray, sem: np.ndarray, search_nm: float, tolerance_nm: float):
    """(fraction of the SEM points paired with a design point, (ShiftMatch, tied)) after the shift
    search."""
    match, tied = match_with_shift(design, sem, search_nm, tolerance_nm)
    return (match.score / len(sem) if len(sem) else 0.0), (match, tied)


def inside_frame(centers: np.ndarray, sizes: np.ndarray, fov_nm, margin_nm: float = 1.0) -> np.ndarray:
    """(N,) bool: contacts whose bounding box stays inside the FOV frame (centred on (0, 0)).

    A contact touching the frame may be cut by it, which moves its centre; the SEM detection
    drops border contacts for the same reason.
    """
    half = np.asarray(fov_nm, dtype=float) / 2
    return np.all(np.abs(centers) + sizes / 2 < half - margin_nm, axis=1)


def choose_design_contacts(
    layout,
    layer: tuple[int, int],
    fov_nm,
    sem_local: np.ndarray,
    search_nm: float = 100.0,
    min_fraction: float = 0.5,
    tolerance_nm: float = 10.0,
    seconds: dict | None = None,
) -> DesignContacts:
    """Read the design contacts with whichever tone matches the SEM contacts.

    Normal tone first (holes = drawn shapes; contacts touching the FOV frame dropped). Matching
    allows an unknown tile shift up to search_nm and pairs within tolerance_nm after it
    (matching.match_with_shift). If fewer than min_fraction of the SEM contacts (sem_local,
    tile-local nm) match a design contact, try tone reversed (frame-touching holes are dropped by
    its reader). If that does not reach min_fraction either, the better of the two is returned
    with ok=False. seconds, if given, gets the time of each step: contacts (normal tone read), shift (its
    shift search), reversed (the tone-reversed read and search; 0 if not tried).
    """
    seconds = {} if seconds is None else seconds
    t_start = time.perf_counter()
    def result(centers, reversed_tone, fraction, match, ok):
        shift_match, tied = match
        return DesignContacts(centers, reversed_tone, fraction, ok, shift_match.shift, tied)

    normal, sizes = read_contacts(layout, *layer)
    normal = normal[inside_frame(normal, sizes, fov_nm)]
    t_contacts = time.perf_counter()
    normal_fraction, normal_match = matched_fraction(normal, sem_local, search_nm, tolerance_nm)
    t_shift = time.perf_counter()
    seconds.update(contacts=t_contacts - t_start, shift=t_shift - t_contacts, reversed=0.0)
    if normal_fraction >= min_fraction:
        return result(normal, False, normal_fraction, normal_match, ok=True)

    reversed_, _ = read_contacts_tone_reversed(layout, *layer, frame_nm=tuple(fov_nm))
    reversed_fraction, reversed_match = matched_fraction(reversed_, sem_local, search_nm, tolerance_nm)
    seconds["reversed"] = time.perf_counter() - t_shift
    if reversed_fraction >= min_fraction:
        return result(reversed_, True, reversed_fraction, reversed_match, ok=True)
    if reversed_fraction > normal_fraction:
        return result(reversed_, True, reversed_fraction, reversed_match, ok=False)
    return result(normal, False, normal_fraction, normal_match, ok=False)


def design_outlines(layout, layer: tuple[int, int], fov_nm, tone_reversed: bool) -> list[np.ndarray]:
    """Outlines ((M, 2) tile-local nm) of a tile's design contacts in the tone chosen by
    choose_design_contacts, in the order of its centres: the same merge and the same frame filter, from
    one merge of the file (centre and bounding box taken from the outline; a contact has no holes)."""
    fov_nm = np.asarray(fov_nm, dtype=float)
    if tone_reversed:
        return contact_outlines(layout, *layer, tone_reversed=True, frame_nm=tuple(fov_nm))
    return outlines_inside_frame(contact_outlines(layout, *layer), fov_nm)


def design_shapes_px(oas_path, layer: tuple[int, int], image_shape: tuple[int, int], pixel_nm: float) -> list | None:
    """An image's design clip as its drawn shapes (io.design.drawn_shapes: rings) in the image's pixel frame, for
    find_contours' design_shapes (D199); None without a clip (no file named, or no such file)."""
    if not oas_path or not Path(oas_path).is_file():
        return None
    return [[tile_nm_to_pixel(ring, image_shape, pixel_nm) for ring in rings]
            for rings in drawn_shapes(load_layout(oas_path), *layer)]


def outlines_inside_frame(outlines: list[np.ndarray], fov_nm) -> list[np.ndarray]:
    """The normal-tone outlines (tile-local nm) whose bounding box stays inside the FOV frame (inside_frame): the
    contacts choose_design_contacts keeps in normal tone."""
    if not outlines:
        return []
    centers = np.array([polygon_centroid(o) for o in outlines])
    sizes = np.array([o.max(axis=0) - o.min(axis=0) for o in outlines])
    return [o for o, keep in zip(outlines, inside_frame(centers, sizes, np.asarray(fov_nm, dtype=float))) if keep]


@dataclass
class TileResult:
    image: np.ndarray | None    # uint8, as loaded; None: read from MaskReg's store without its pixels (D193)
    center_nm: np.ndarray       # (2,) nominal mask position of the image centre, nm
    fov_nm: np.ndarray          # (2,) field of view (width, height), nm
    pixel_size_nm: float
    otsu: DetectedContacts      # pixel frame: initial detection (detect_contacts, any method)
    refined: DetectedContacts   # pixel frame: detected contours moved to their edges (refine_edges; the
                                # detected ones with refinement "none"): what the tile is measured with
    design: DesignContacts      # design contacts in the tone that matches the SEM
    oas_path: Path | None = None  # the tile's design file (read again to measure contact sizes)
    seconds: dict[str, float] = field(default_factory=dict)  # time per step of process_tile (logged)
    low_contrast: int = 0         # detected contacts dropped by the contrast check (process_tile min_contrast)
    # Mask position of the .oas file's (0, 0) when it is not center_nm: a realigned tile (realign.realign_tiles),
    # whose design contacts come from all files, not from its own (only drawn, never measured).
    oas_center_nm: np.ndarray | None = None
    stored_shape: tuple[int, int] | None = None  # (rows, columns) of an image read from the store without its pixels

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, columns) of the image, with or without its pixels."""
        return self.image.shape if self.image is not None else self.stored_shape

    def sem_points_nm(self, refined: bool = True) -> np.ndarray:
        """SEM contact centres in mask nm at the nominal placement."""
        found = self.refined if refined else self.otsu
        return pixel_to_tile_nm(found.centers, self.shape, self.pixel_size_nm) + self.center_nm

    def design_points_nm(self) -> np.ndarray:
        """Design contact centres in mask nm (tile-local + nominal centre; the design never moves)."""
        return self.design.centers + self.center_nm

    def contact_sizes(self, layer: tuple[int, int], roi_width_nm: float,
                      refined: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) area (nm²), xCD and yCD (nm) of the SEM contacts, in the order of sem_points_nm, and
        (K, 3) of the design contacts, in the order of design_points_nm, outlines read again from the
        .oas (design_outlines; none without one). geometry.polygon.contact_sizes: chords through the
        centre, averaged over a band roi_width_nm wide, one chord per SEM pixel."""
        found = self.refined if refined else self.otsu
        outlines = [pixel_to_tile_nm(c, self.shape, self.pixel_size_nm) for c in found.contours]
        centers = pixel_to_tile_nm(found.centers, self.shape, self.pixel_size_nm)
        sem = contact_sizes(outlines, centers, roi_width_nm, self.pixel_size_nm)
        if self.oas_path is None or self.oas_center_nm is not None or len(self.design.centers) == 0:
            return sem, np.full((len(self.design.centers), 3), np.nan)
        design_shapes = design_outlines(load_layout(self.oas_path), layer, self.fov_nm, self.design.reversed)
        if len(design_shapes) != len(self.design.centers):  # the same file read the same way: should not happen
            raise ValueError(f"{self.oas_path.name}: {len(design_shapes)} design outlines for "
                             f"{len(self.design.centers)} design contacts")
        design = contact_sizes(design_shapes, self.design.centers, roi_width_nm, self.pixel_size_nm)
        return sem, design


def prepared_image(image: np.ndarray, background_px: float = 0.0, dark_contacts: bool = True, denoise: str = "none",
                   median_px: int = 3, nlm_h: float = 10.0, tv_weight: float = 0.1, upscale: int = 1,
                   log: StepLog | None = None) -> np.ndarray:
    """The image the contacts are found in (find_contacts): with its background flattened over background_px
    (features.contact.flatten_background) if that is > 0, then denoised (denoised_image: method `denoise` with its
    option), then upscaled `upscale` times (upscaled_image); with none of them, the image itself. Denoised before it
    is upscaled: interpolation spreads each noisy pixel over several, which no longer look like noise (D132).
    log: if given, gets the time of the flattening and of the denoising, each only if it is done (D157)."""
    flat = image
    if background_px > 0:
        with timed(log, "flatten the background"):
            flat = flatten_background(image, background_px, dark_contacts)
    return upscaled_image(denoised_image(flat, denoise, median_px, nlm_h, tv_weight, log), upscale)


def find_contacts(
    image: np.ndarray,
    *,  # 22 options: by name only
    background_px: float = 0.0,
    denoise: str = "none",
    median_px: int = 3,
    nlm_h: float = 10.0,
    tv_weight: float = 0.1,
    upscale: int = 1,
    detection: str = "otsu",
    dark_contacts: bool = True,
    detection_blur_px: float = 1.5,
    equalize: str = "none",
    clahe_clip: float = 2.0,
    clahe_tiles: int = 8,
    min_area_px: int = 20,
    max_area_px: int = 0,
    min_solidity: float = BAND_MIN_SOLIDITY,
    min_contrast: float = 0.0,
    refinement: str = "mid-level",
    search_px: float = 5.0,
    edge_step_px: float = 0.25,
    edge_blur_px: float = 1.0,
    normal_span: int = 3,
    seconds: dict | None = None,
) -> tuple[DetectedContacts, DetectedContacts, int]:
    """The contacts of one SEM image (uint8), as every run finds them: (detected, refined, how many detected contacts
    the contrast check dropped). The options are the settings of the same names (analysis.CONTOUR_SETTINGS, D128).

    Every step works on prepared_image (background_px > 0: the background flattened first, D130; denoise: then
    denoised, D132; upscale > 1: then upscaled that many times, D131). The options in pixels, and normal_span (contour
    points), are those of the image as given: in the upscaled image they are `upscale` times larger (areas its square),
    and the contacts are returned in the image's own pixels.
    detected: features.contact.detect_contacts with method `detection` ("otsu", "otsu3" or "band"), blur, equalization
    for the threshold only (equalize, clahe_clip, clahe_tiles: contact_mask, D167; the tiles are a count per side, the
    same upscaled), area limits
    (max_area_px 0: no limit) and, for "band" only, min_solidity; then, if min_contrast > 0, without the contacts whose
    contrast against a ring around them is below this many noise sigma (contact_contrast, on the image not upscaled,
    denoised if asked: its own noise; false contacts in images without pattern). refined: features.edges.refine_edges
    with edge rule `refinement` ("mid-level", "steepest gradient" or "threshold"), or with "none" the detected contacts
    themselves: either way what the tile is measured with. seconds: if given, gets the time of each step ("detect" includes the
    flattening, the denoising and the upscaling, "refine").
    """
    t_start = time.perf_counter()
    image = prepared_image(image, background_px, dark_contacts, denoise, median_px, nlm_h, tv_weight)
    f = upscale
    big = upscaled_image(image, f)
    detected = detect_contacts(big, dark_contacts, detection_blur_px * f, min_area_px * f ** 2,
                               max_area_px * f ** 2 or None, detection, min_solidity if detection == "band" else None,
                               equalize, clahe_clip, clahe_tiles)
    found = len(detected.centers)
    if min_contrast > 0:
        detected = keep_contacts(detected, contact_contrast(image, in_image_pixels(detected, f)) >= min_contrast)
    t_detect = time.perf_counter()
    refined = detected if refinement == "none" else refine_edges(
        big, detected, dark_contacts, search_px * f, edge_step_px * f, edge_blur_px * f, normal_span * f, refinement)
    if seconds is not None:
        seconds.update(detect=t_detect - t_start, refine=time.perf_counter() - t_detect)
    return in_image_pixels(detected, f), in_image_pixels(refined, f), found - len(detected.centers)


def find_lines(
    image: np.ndarray,
    *,  # by name only
    background_px: float = 0.0,
    denoise: str = "none",
    median_px: int = 3,
    nlm_h: float = 10.0,
    tv_weight: float = 0.1,
    upscale: int = 1,
    detection: str = "otsu",
    dark_contacts: bool = True,
    detection_blur_px: float = 1.5,
    equalize: str = "none",
    clahe_clip: float = 2.0,
    clahe_tiles: int = 8,
    refinement: str = "mid-level",
    search_px: float = 5.0,
    edge_step_px: float = 0.25,
    edge_blur_px: float = 1.0,
    connectivity: int | None = None,
) -> tuple[LineEdges, LineEdges]:
    """The horizontal lines of one SEM image (uint8), as find_contacts finds contacts (D153): (detected, refined),
    each edge at every column of the image, in its own pixels (features.lines). The options are the contour settings
    of the same names (analysis.LINE_SETTINGS); dark_contacts: the lines are darker than the spaces. On
    prepared_image, upscaled `upscale` times, the options in pixels multiplied by it, as for contacts; refinement
    "none": the detected edges."""
    image = prepared_image(image, background_px, dark_contacts, denoise, median_px, nlm_h, tv_weight)
    f = upscale
    big = upscaled_image(image, f)
    detected = detect_lines(big, dark_contacts, detection_blur_px * f, detection, equalize, clahe_clip, clahe_tiles,
                            connectivity=connectivity)
    refined = detected if refinement == "none" else refine_line_edges(
        big, detected, dark_contacts, search_px * f, edge_step_px * f, edge_blur_px * f, refinement)
    return in_image_lines(detected, f), in_image_lines(refined, f)


def find_contours(
    image: np.ndarray,
    *,  # by name only
    background_px: float = 0.0,
    denoise: str = "none",
    median_px: int = 3,
    nlm_h: float = 10.0,
    tv_weight: float = 0.1,
    upscale: int = 1,
    detection: str = "otsu",
    dark_contacts: bool = True,
    detection_blur_px: float = 1.5,
    equalize: str = "none",
    clahe_clip: float = 2.0,
    clahe_tiles: int = 8,
    min_area_px: int = 20,
    max_area_px: int = 0,
    refinement: str = "mid-level",
    search_px: float = 5.0,
    edge_step_px: float = 0.25,
    edge_blur_px: float = 1.0,
    normal_span: int = 3,
    log: StepLog | None = None,
    design_shapes: list | None = None,
    design_search_px: float = 0.0,
    inner_only: bool = False,
    max_edge_noise_px: float = 0.0,
    smooth_window: int = 0,
    edges_before_denoise: bool = False,
    undenoised: np.ndarray | None = None,
    canny_high: float = 0.0,
    canny_low_ratio: float = 0.5,
    min_length_px: int = 10,
) -> tuple[Contours, Contours]:
    """The contours of any pattern in one SEM image (uint8), as find_contacts finds contacts (D155): (detected,
    refined), in the image's own pixels (features.contours): the boundary of every region, of any shape, open where
    the region runs out of the image. The options are the contour settings of the same names
    (analysis.ANY_SHAPE_SETTINGS); dark_contacts: the regions are the darker side. On prepared_image, upscaled
    `upscale` times, the options in pixels multiplied by it (areas by its square), as for contacts; refinement
    "none": the detected contours. log: if given, gets the time of every step (the contour diagnosis log, D157).
    design_shapes (D199, detection band only): the image's design clip as drawn shapes (design_shapes_px); given, only
    the insides of the patterns are kept, the side of each band the clip says (features.design_side), the clip placed
    by a shift up to design_search_px (pixels of the image); both contours carry how (Contours.side). None: both sides
    of every band, as before. inner_only (D200, any detection since D201): the inner contour of every band, from the
    image alone (features.contours.detect_contours). max_edge_noise_px (D202): above 0, the regions whose refined
    edge scatters across itself by more than this (pixels of the image; features.contours.edge_noise over
    normal_span points on each side) are left out, all their contours; counted in log.counts["noisy edge"].
    smooth_window (D204): above 0, the refined contours kept are smoothed last (features.contours.smoothed_contours),
    over this many points times `upscale` (the points are as many as in the upscaled image).
    edges_before_denoise (D205): the edges are refined on the image before the denoising (flattened, upscaled), the
    denoised one only finds the regions; undenoised: that image, before upscaling, when the caller has flattened and
    denoised `image` itself (the contour diagnosis window), else None.
    detection "canny" (D206): no threshold and no regions: Canny's edge pixels (features.canny.canny_edges: blur
    detection_blur_px, canny_high in grey levels per pixel of the image, 0 automatic, canny_low_ratio), each line of
    at least min_length_px pixels a contour at the gradient's peak, facing the brighter side (edge_contours, on the
    image the edges are measured on); refinement none or steepest gradient only; log.counts gets "edge pixels" and
    "canny high" (the threshold used, per pixel of the image)."""
    if design_shapes is not None and detection != "band":
        raise ValueError(f"The inner side from the design needs detection band, not {detection!r}")
    if detection == CANNY and (refinement in ("mid-level", "threshold") or inner_only):
        raise ValueError(f"Detection canny finds edges, not regions: it cannot go with refinement {refinement} or "
                         f"inner contours only")
    flat = prepared_image(image, background_px, dark_contacts, log=log)  # the background flattened, if asked
    image = denoised_image(flat, denoise, median_px, nlm_h, tv_weight, log)
    f = upscale
    with timed(log, "upscale"):
        big = upscaled_image(image, f)
    measured = big
    if edges_before_denoise and (denoise != "none" or undenoised is not None):
        with timed(log, "upscale the image before the denoising, for the edges"):
            measured = upscaled_image(flat if undenoised is None else undenoised, f)
    if detection == CANNY:
        with timed(log, "Canny edge pixels"):
            edges, high = canny_edges(big, detection_blur_px * f, canny_high / f, canny_low_ratio)
        with timed(log, "follow every edge line, each pixel to the gradient's peak"):
            detected = edge_contours(edges, measured, min_length_px * f, normal_span * f, detection_blur_px * f)
        labels, dark_contacts = None, True  # the contours face the brighter side, as a dark region's
        if log is not None:
            log.counts.update({"edge pixels": int(edges.sum()), "canny high": high * f})
    else:
        detected, labels = detect_contours(big, dark_contacts, detection_blur_px * f, min_area_px * f ** 2,
                                           max_area_px * f ** 2 or None, detection, normal_span * f, log,
                                           equalize, clahe_clip, clahe_tiles, inner_only)
    if design_shapes is not None:
        with timed(log, "inner side from the design: place the clip, keep the regions it says are inside"):
            detected, side = inner_side(detected, labels, design_shapes, f, design_search_px)
        detected = replace(detected, side=side)
    try:
        refined = detected if refinement == "none" else refine_contours(
            measured, detected, labels, dark_contacts, search_px * f, edge_step_px * f, edge_blur_px * f, refinement,
            log)
    except (MemoryError, cv2.error) as error:
        if isinstance(error, cv2.error) and error.code != cv2.Error.StsNoMem:
            raise
        step = log.failed_step if log is not None and log.failed_step else "refine contours"
        raise MemoryError(f"Contour refinement: {step}; working image {big.shape[1]} x {big.shape[0]}, "
                          f"upscale={f}, denoise={denoise}. {error}") from error
    with timed(log, "back to the image's own pixels"):
        detected, refined = in_image_contours(detected, f), in_image_contours(refined, f)
    if max_edge_noise_px > 0:  # in the image's pixels; the points are still as many as in the upscaled image
        with timed(log, "edge noise of every region, leave out the noisy ones"):
            detected, refined = without_noisy_edges(detected, refined, max_edge_noise_px, normal_span * f)
        if log is not None:
            log.counts["noisy edge"] = refined.left_out["noisy edge"]
    if smooth_window > 0:
        with timed(log, "smooth the contours"):
            refined = smoothed_contours(refined, smooth_window * f)
    return detected, refined


def process_tile(
    image_path: str | Path,
    oas_path: str | Path | None,
    center_nm,
    fov_nm,
    layer: tuple[int, int],
    search_px: float = 5.0,
    design_search_nm: float = 100.0,
    min_match_fraction: float = 0.5,
    detection: str = "otsu",
    design_tolerance_nm: float = 10.0,
    match_design: bool = True,
    min_contrast: float = 0.0,
    refinement: str = "mid-level",
    **contour_options,
) -> TileResult:
    """Load one tile and find its SEM and design contacts.

    center_nm: (x, y) mask position of the image centre; fov_nm: (width, height), nm.
    layer: (layer, datatype) of the contacts in the .oas. The design tone is chosen by matching
    against the refined SEM centres (choose_design_contacts: shift search up to design_search_nm,
    pairs within design_tolerance_nm). match_design False: the design is read in normal tone without matching it
    to the SEM (ok, NaN fraction), for images that do not show their own design (realign.realign_tiles).
    The SEM contacts: find_contacts with search_px, detection, min_contrast, refinement and contour_options (its
    other options; their defaults if not given). `refined` holds what the tile is measured with: the design tone is
    chosen with its centres, and sem_points_nm() gives them.
    """
    t_start = time.perf_counter()
    image = load_sem_image(image_path)
    fov_nm = np.asarray(fov_nm, dtype=float)
    pixel_size_nm = fov_nm[0] / image.shape[1]
    seconds = {"read": time.perf_counter() - t_start, "detect": 0.0, "refine": 0.0,  # in the order of the steps
               "oas": 0.0, "contacts": 0.0, "shift": 0.0, "reversed": 0.0}
    otsu, refined, low_contrast = find_contacts(image, detection=detection, min_contrast=min_contrast,
                                                refinement=refinement, search_px=search_px, seconds=seconds,
                                                **contour_options)
    t_refine = time.perf_counter()
    if oas_path is None:
        design = DesignContacts(np.empty((0, 2)), False, 0.0, ok=False)
    else:
        layout = load_layout(oas_path)
        seconds["oas"] = time.perf_counter() - t_refine
        sem_local = pixel_to_tile_nm(refined.centers, image.shape, pixel_size_nm)
        if not match_design:
            centers, sizes = read_contacts(layout, *layer)
            design = DesignContacts(centers[inside_frame(centers, sizes, fov_nm)], False, np.nan, ok=True)
            seconds["contacts"] = time.perf_counter() - t_refine - seconds["oas"]
        else:
            design = choose_design_contacts(layout, layer, fov_nm, sem_local,
                                            design_search_nm, min_match_fraction, design_tolerance_nm, seconds)

    return TileResult(
        image=image,
        center_nm=np.asarray(center_nm, dtype=float),
        fov_nm=fov_nm,
        pixel_size_nm=pixel_size_nm,
        otsu=otsu,
        refined=refined,
        design=design,
        oas_path=None if oas_path is None else Path(oas_path),
        seconds=seconds,
        low_contrast=low_contrast,
    )


@dataclass
class PairResult:
    i: int            # tile A (index into the tile list)
    j: int            # tile B
    box: tuple        # nominal overlap box (x_min, x_max, y_min, y_max), mask nm
    ia: np.ndarray    # matched contacts: indices into tile A's points
    ib: np.ndarray    # ... and into tile B's points (same physical contacts)
    fit: OverlapFit   # robust B − A translation; fit.inliers marks the contacts used


@dataclass
class RejectedPair:
    i: int
    j: int
    box: tuple       # nominal overlap box, mask nm
    in_box: int      # contacts in the overlap box: the smaller of the two tiles' counts (image by image: of the
                     # contacts both should see where the placement puts them, seen_pairs)
    matched: int     # contacts that paired up (fewer than min_matched; image by image: or than MIN_AGREEMENT of in_box)
    # True: both tiles had at least min_matched contacts in the overlap, yet they did not pair up
    # (e.g. a B − A offset beyond the match gate). False: the overlap holds too few contacts to
    # be used (e.g. a corner-only overlap).
    failed: bool


@dataclass
class StitchResult:
    pairs: list[PairResult]        # pairs used in the solve
    rejected: list[RejectedPair]   # overlapping pairs not used (fewer than min_matched matches)
    corrections: np.ndarray        # (n_tiles, 2) translation added to each nominal centre, nm;
                                   # NaN for tiles that could not be stitched to the others

    @property
    def unplaced(self) -> np.ndarray:
        """Indices of the tiles that could not be stitched (NaN correction)."""
        return np.flatnonzero(np.isnan(self.corrections[:, 0]))


def stitch_tiles(
    points: list[np.ndarray],
    centers: np.ndarray,
    fovs: np.ndarray,
    max_match_nm: float = 25.0,
    outlier_factor: float = 3.0,
    min_matched: int = 5,
    label: str = "SEM",
    only_pairs: set | None = None,
    guide: np.ndarray | None = None,
    *, y_only: bool = False,
) -> StitchResult:
    """Pairwise overlap fits and the per-tile translation corrections.

    points: per tile, contact centres (SEM or design) in mask nm at the nominal placement.
    label: what is being stitched, for the warning text.
    centers, fovs: (n_tiles, 2) nominal tile centres and fields of view, nm.
    max_match_nm: largest expected B − A offset (stage error); must stay below half the pitch.
    Pairs with fewer than min_matched matched contacts are not used; they are kept in
    `rejected`. Each used pair is weighted by its number of inlier contacts.
    only_pairs: if given, only these overlapping pairs (i, j), i < j, are stitched (e.g.
    measurement_pairs); the other overlaps are ignored.
    guide: optional (n_tiles, 2) corrections of a first stitching (e.g. in measurement order): the contacts
    of a pair are paired after moving tile j by the B − A shift it predicts (guide_i − guide_j), so an
    offset of about one pitch (drift between images taken far apart in time) cannot pair them one contact
    row off; the shift is then fitted on the paired contacts as they are. A pair with a tile the guide
    did not place is paired as without a guide.
    y_only: horizontal bands span the overlap in x. Compare their heights and fit only a y shift.
    Warns if a pair failed to match or a tile could not be stitched (see StitchResult).
    """
    pairs, rejected = [], []
    if y_only:
        points = [p * [0.0, 1.0] for p in points]
        if guide is not None:
            guide = guide * [0.0, 1.0]
    for i, j, box in overlapping_pairs(centers, fovs):
        if only_pairs is not None and (i, j) not in only_pairs:
            continue
        predicted = predicted_shift(guide, i, j)
        match_box = (-np.inf, np.inf, *box[2:]) if y_only else box
        ia, ib = match_overlap(points[i], points[j] - predicted, match_box, max_match_nm)
        if len(ia) >= min_matched:
            fit = fit_overlap(points[i][ia], points[j][ib], outlier_factor=outlier_factor)
            pairs.append(PairResult(i, j, box, ia, ib, fit))
        else:
            in_box = min(len(points_in_box(points[i], match_box)), len(points_in_box(points[j], match_box)))
            rejected.append(RejectedPair(i, j, box, in_box, len(ia), failed=in_box >= min_matched))
    return solved_stitching(len(centers), pairs, rejected, label)


def solved_stitching(n_tiles: int, pairs: list[PairResult], rejected: list[RejectedPair], label: str) -> StitchResult:
    """The per-tile translation corrections from the used pairs (solve_tile_shifts, each pair weighted by its inlier
    contacts), with a warning about the failures (label: what was stitched)."""
    corrections = solve_tile_shifts(
        n_tiles,
        [(p.i, p.j) for p in pairs],
        [p.fit.shift for p in pairs],
        weights=[p.fit.inliers.sum() for p in pairs],
    )
    result = StitchResult(pairs, rejected, corrections)
    _warn_about_failures(result, label)
    return result


def predicted_shift(guide: np.ndarray | None, i: int, j: int) -> np.ndarray:
    """(2,) the B − A shift of pair (i, j) that the corrections `guide` predict (guide_i − guide_j, from
    t_i − t_j = d_ij), nm; 0 without a guide or if it did not place both tiles."""
    if guide is None:
        return np.zeros(2)
    shift = guide[i] - guide[j]
    return shift if np.isfinite(shift).all() else np.zeros(2)


def slipped_pairs(stitch: StitchResult, guide: np.ndarray, tolerance_nm: float) -> list[tuple[int, int]]:
    """Used pairs (i, j) of stitch whose fitted shift differs from the one `guide` predicts
    (predicted_shift) by more than tolerance_nm, e.g. contacts paired one row off; pairs with a tile
    the guide did not place are not checked."""
    return [(p.i, p.j) for p in stitch.pairs if np.isfinite(guide[[p.i, p.j]]).all()
            and np.linalg.norm(p.fit.shift - predicted_shift(guide, p.i, p.j)) > tolerance_nm]


PAIRING_GATE = 0.25  # contacts pair within this fraction of the contact spacing (well below half of it)
MIN_AGREEMENT = 0.5  # an overlap lines up only if at least this share of its contacts pair (overlap_checks)
LINED_UP = 0.5  # placed_image_by_image: a shift competes if it pairs at least this fraction of the most pairs of any
MIN_EXTRA = 2.0  # placed_image_by_image: contacts without a partner a shift may have beyond counting noise (ties)


def contact_spacing(points: list[np.ndarray]) -> float:
    """The typical distance between neighbouring contacts, nm (the pitch of a contact array): over the tiles, the
    median of each tile's median distance from a contact to its nearest one. NaN if no tile has two contacts."""
    spacings = [np.median(cKDTree(p).query(p, k=2)[0][:, 1]) for p in points if len(p) >= 2]
    return float(np.median(spacings)) if spacings else np.nan


def seen_pairs(a: np.ndarray, b: np.ndarray, gate: float) -> tuple[int, np.ndarray, np.ndarray]:
    """Two images' placed contacts a (N, 2), b (M, 2), mask nm: the contacts of each that the other should see, and
    their pairs within gate (D137). A contact should be seen by the other image if it lies inside the box of all the
    other's contacts (grown by gate), so the rows an image loses at its own frame are not expected of it.
    Returns (seen, ia, ib): seen, how many such contacts the image with fewer has; a[ia[k]] is paired with b[ib[k]]."""
    none = np.empty(0, int)
    if len(a) == 0 or len(b) == 0:
        return 0, none, none
    in_a = points_in_box(a, (b[:, 0].min(), b[:, 0].max(), b[:, 1].min(), b[:, 1].max()), margin=gate)
    in_b = points_in_box(b, (a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()), margin=gate)
    if len(in_a) == 0 or len(in_b) == 0:
        return 0, none, none
    ia, ib = match_points_tree(a[in_a], b[in_b], gate)  # trees: this is the placement's hot loop
    return min(len(in_a), len(in_b)), in_a[ia], in_b[ib]


@dataclass
class Placement:
    correction: np.ndarray  # (2,) added to the image's nominal position, nm
    pairs: int              # its contacts paired with those of its placed neighbours
    seen: int               # the contacts they should see of each other (per overlap, of the image with fewer)
    rms_nm: float = np.nan  # residual of those pairs after their robust fit (capped_rms), nm

    @property
    def agreement(self) -> float:
        return self.pairs / self.seen if self.seen else 0.0


def fitted_placement(points: list[np.ndarray], corrections: np.ndarray, placed: list[int], k: int,
                     correction: np.ndarray, gate: float, steps: int = 5) -> Placement:
    """Tile k moved from `correction` to where its contacts line up with those of its placed neighbours (at their
    corrections): its pairs with them (seen_pairs, all neighbours together) move it by their robust fit
    (fit_overlap) and are paired again, until it moves less than 0.01 nm or after `steps`."""
    for _ in range(steps):
        mine, theirs, seen = [], [], 0
        for o in placed:
            a, b = points[o] + corrections[o], points[k] + correction
            n, ia, ib = seen_pairs(a, b, gate)
            theirs.append(a[ia])
            mine.append(b[ib])
            seen += n
        mine, theirs = np.concatenate(mine), np.concatenate(theirs)
        if len(mine) == 0:
            return Placement(correction, 0, seen)
        fit = fit_overlap(mine, theirs)  # mine + fit.shift = theirs
        if np.linalg.norm(fit.shift) < 0.01:
            break
        correction = correction + fit.shift
    return Placement(correction, len(mine), seen, capped_rms(fit))


def capped_rms(fit: OverlapFit, outlier_factor: float = 3.0) -> float:
    """The rms residual length of a fit's pairs (fit_overlap), nm, over every pair, each counted at most at the fit's
    outlier limit (outlier_factor times the median length): an outlier counts but cannot dominate, and the fit leaving
    out the largest residuals of a few pairs cannot make it small (OverlapFit.rms of the inliers can); per degree of
    freedom (n / (n − 1): the fit takes one)."""
    squared = (fit.residuals ** 2).sum(axis=1)
    n = len(squared)
    capped = np.minimum(squared, outlier_factor ** 2 * np.median(squared))
    return float(np.sqrt(capped.mean() * n / max(n - 1, 1)))


def ties(best: Placement, other: Placement) -> bool:
    """Whether `other` agrees as well as `best` up to counting noise: counted on best's contacts, it leaves fewer than
    MIN_EXTRA more contacts without a partner than best, plus three times the square root of best's own number (the
    spread of a count). Like matching.near_ties, with the noise of contacts not detected added."""
    extra = (best.agreement - other.agreement) * best.seen
    return extra < MIN_EXTRA + 3 * np.sqrt(best.seen - best.pairs)


def fits_as_well(best: Placement, other: Placement) -> bool:
    """Whether `other` fits as well as `best` up to the noise of their residuals (capped_rms): the log of the ratio of
    their mean squared residuals within three times its spread (2 / degrees of freedom of each: two per pair)."""
    if not other.pairs:
        return False
    if best.rms_nm == 0:
        return other.rms_nm == 0
    return 2 * np.log(other.rms_nm / best.rms_nm) < 3 * np.sqrt(1 / best.pairs + 1 / other.pairs)


def placement_options(points: list[np.ndarray], corrections: np.ndarray, placed: list[int], k: int, shared: dict,
                      search_nm: float, gate: float, min_matched: int, by_fit: bool = False) -> list[Placement]:
    """The ways to place tile k against its placed neighbours `placed` that agree best, smallest correction first; []
    if none. Its candidate shifts (matching.candidate_shifts of its overlap contacts against theirs, any size up to
    search_nm from where tile k is: its correction, or its nominal position if it has none) are each refined until
    they settle (fitted_placement). Those pairing fewer than min_matched contacts,
    LINED_UP times as many as the one pairing the most (e.g. a sliver of an overlap whose few contacts happen to
    pair) or MIN_AGREEMENT of what they should are left out; of the others, the one agreeing best and those tied with
    it (ties). by_fit (stitching method fingerprint, D144): every candidate, no LINED_UP, as the true shift can pair
    far fewer contacts than one a pitch off (its overlap thinner), and no ties either, as a contact or two lost at the
    image frame then outvote the residuals; the residuals choose among the options (fitted_options)."""
    start = np.nan_to_num(corrections[k])
    theirs = np.concatenate([points[o][shared[o, k]] + corrections[o] for o in placed])
    mine = np.concatenate([points[k][shared[k, o]] + start for o in placed])
    shifts = candidate_shifts(theirs, mine, search_nm, gate, max_candidates=None if by_fit else 9)
    fits = [fitted_placement(points, corrections, placed, k, start - shift, gate)  # mine + correction = theirs
            for shift in shifts]
    most = 0 if by_fit else max((f.pairs for f in fits), default=0)
    fits = [f for f in fits if f.pairs >= max(min_matched, LINED_UP * most) and f.agreement >= MIN_AGREEMENT]
    if not fits:
        return []
    if not by_fit:
        fits = agreeing_best(fits)
    return sorted(fits, key=lambda f: np.linalg.norm(f.correction))


def agreeing_best(options: list[Placement]) -> list[Placement]:
    """Of the options, the one agreeing best and those tied with it (ties)."""
    best = max(options, key=lambda f: f.agreement)
    return [f for f in options if ties(best, f)]


def fitting_best(options: list[Placement]) -> list[Placement]:
    """Of the options, the one with the smallest residual and those fitting as well (fits_as_well)."""
    best = min(options, key=lambda f: np.nan_to_num(f.rms_nm, nan=np.inf))
    return [f for f in options if fits_as_well(best, f)]


def fitted_options(options: list[Placement]) -> list[Placement]:
    """Of the options, those fitting best (fitting_best) and, of those, the ones agreeing best (agreeing_best), in the
    order given: one, where the residuals tell the options apart; where they do not, those image by image would keep
    (placement_options)."""
    return agreeing_best(fitting_best(options)) if options else []


def clearly_better(options: list[Placement], placement: Placement, by_fit: bool = False) -> bool:
    """Whether one of the options is clearly better than `placement`: agrees clearly better (ties); by_fit
    (fingerprint, D144) as that method chooses (fitted_options): fits clearly better, or fits as well as the best
    fitting one and agrees clearly better."""
    if by_fit and options:
        options = fitting_best(options + [placement])
        if not any(f is placement for f in options):
            return True
        options = [f for f in options if f is not placement]
    return bool(options) and not ties(max(options, key=lambda f: f.agreement), placement)


def placed_image_by_image(points: list[np.ndarray], centers: np.ndarray, fovs: np.ndarray, search_nm: float,
                          min_matched: int = 5) -> np.ndarray:
    """(n_tiles, 2) corrections that place the tiles one image at a time, as the guide of stitch_tiles (stitching
    method "image by image", D133, D138).

    points: per tile, contact centres in mask nm at the nominal placement; centers, fovs: (n_tiles, 2), nm.
    The image with the most contacts in its overlaps stays where it is (correction 0). Then, again and again, one
    image is placed against all its placed neighbours at once, one shift for all its overlaps, so they cannot
    disagree by a pitch, as overlaps paired one by one at the stage position do once the images lie more than half a
    pitch from it. Its options (placement_options) are the shifts that agree best: of the contacts the images should
    see of each other, the share that pair (seen_pairs, within PAIRING_GATE times contact_spacing, wide against the
    noise; the fit is robust, so no tolerance near the noise decides). On a repeating pattern every shift by a whole
    pitch agrees as well; where it does not repeat (e.g. missing contacts), one that pairs only part of the contacts
    does not. Of the images waiting, one with a clear option (one shift) is placed first; only when none is left, one
    with several (tied: nothing in its overlaps tells them apart), taking the smallest, which puts the image nearest
    its stage position (the user's rule, D48). So an image whose few overlap contacts happen to repeat does not
    decide for the neighbours placed after it (the rule of matching.consistent_choice, D49). Either way the waiting
    image sharing the most contacts with the placed ones goes first. An image without options waits for more placed
    neighbours; one never placed gets NaN.
    """
    return _placed_one_at_a_time(points, centers, fovs, search_nm, min_matched, by_fit=False)[0]


@dataclass
class FingerprintChoice:
    options: int   # shifts of the image pairing min_matched and MIN_AGREEMENT of their contacts (placement_options)
    fitting: int   # of those, the ones fitting best (fitting_best); 1: the residual chose
    tied: int      # of those, the ones agreeing best (agreeing_best); > 1: the smallest correction taken
    ratio: float   # residual of the second best fitting option / that of the best; NaN with one option
    rms_nm: float  # residual of the option taken, nm


def placed_by_fingerprint(points: list[np.ndarray], centers: np.ndarray, fovs: np.ndarray, search_nm: float,
                          min_matched: int = 5) -> tuple[np.ndarray, list[FingerprintChoice]]:
    """placed_image_by_image with each image's shift chosen first by the residual of its pairs: the guide of the
    stitching method "fingerprint" (D144).

    On a repeating pattern every whole-pitch shift of an image agrees as well (placement_options, by_fit: every
    candidate up to search_nm). At the true one each pair is one contact seen twice, so the two differ only by the
    measurement noise; a whole pitch off each pair is two neighbouring contacts, which differ also by their own
    placement errors on the mask. So of the options, those fitting as well as the one with the smallest residual are
    kept (fitting_best): one, where the mask's placement errors are larger than the noise; several where they are not
    (or the pattern has none), and of those, as image by image, the ones agreeing best, the smallest correction
    first (fitted_options). Returns the corrections and, per image placed against others (in that order), how its
    shift was chosen."""
    return _placed_one_at_a_time(points, centers, fovs, search_nm, min_matched, by_fit=True)


def _placed_one_at_a_time(points: list[np.ndarray], centers: np.ndarray, fovs: np.ndarray, search_nm: float,
                          min_matched: int, by_fit: bool) -> tuple[np.ndarray, list[FingerprintChoice]]:
    """placed_image_by_image (by_fit: placed_by_fingerprint), and how each image's option was chosen."""
    n = len(points)
    gate = PAIRING_GATE * contact_spacing(points)
    shared = {}  # (k, other): indices of tile k's points in its overlap with tile other
    for i, j, box in overlapping_pairs(centers, fovs):
        shared[i, j] = points_in_box(points[i], box, margin=gate)
        shared[j, i] = points_in_box(points[j], box, margin=gate)
    neighbours = [[] for _ in range(n)]
    for i, j in shared:
        neighbours[i].append(j)
    corrections, choices = np.full((n, 2), np.nan), []
    if n == 0:
        return corrections, choices
    gain = np.zeros(n)  # contacts each tile shares with the placed tiles (the fewer of the two sides per overlap)
    options = {}  # tile -> (its placed neighbours when its options were found, the options, those still tied)

    def place(k, correction):
        corrections[k] = correction
        for o in neighbours[k]:
            gain[o] += min(len(shared[k, o]), len(shared[o, k]))

    def clear(k):
        found = options[k][2]
        return all(np.linalg.norm(f.correction - found[0].correction) < gate for f in found)

    def still_tied(found):
        return fitted_options(found) if by_fit else found

    place(int(np.argmax([sum(len(shared[k, o]) for o in neighbours[k]) for k in range(n)])), 0.0)
    while True:
        waiting = np.flatnonzero(np.isnan(corrections[:, 0]) & (gain >= min_matched))
        for k in waiting:
            placed = [o for o in neighbours[k] if not np.isnan(corrections[o, 0])]
            if k not in options or options[k][0] != placed:  # found again only once more neighbours are placed
                found = placement_options(points, corrections, placed, k, shared, search_nm, gate, min_matched, by_fit)
                options[k] = placed, found, still_tied(found)
        found = [k for k in waiting if options[k][2]]
        if not found:
            return corrections, choices
        k = max([k for k in found if clear(k)] or found, key=lambda t: gain[t])
        choices.append(_choice(options[k][1], options[k][2]))
        place(k, options[k][2][0].correction)


def _choice(options: list[Placement], tied: list[Placement]) -> FingerprintChoice:
    """How an image's option was chosen, from its options and those still tied (the first taken)."""
    rms = sorted(f.rms_nm for f in options)
    ratio = np.nan if len(rms) == 1 else (rms[1] / rms[0] if rms[0] > 0 else np.inf)
    return FingerprintChoice(len(options), len(fitting_best(options)), len(tied), ratio, tied[0].rms_nm)


def stitch_image_by_image(points: list[np.ndarray], centers: np.ndarray, fovs: np.ndarray, guide: np.ndarray,
                          outlier_factor: float = 3.0, min_matched: int = 5, label: str = "SEM") -> StitchResult:
    """The stitching image by image after its placement `guide` (placed_image_by_image; D139): every overlap paired
    where the guide places its two images (as without a guide if it did not place one, predicted_shift), within the
    gate of the placement (PAIRING_GATE times contact_spacing, seen_pairs), and used only if it lines up there: at
    least min_matched pairs and MIN_AGREEMENT of the contacts the two should see of each other. Its shift is the
    robust fit of those pairs (fit_overlap), so the precision comes from the fit, not from a gate near the noise; a
    gate a quarter of a pitch wide never pairs a contact with its neighbour. The other overlaps are rejected (failed
    if both images had min_matched contacts to compare). Solved and warned about as by stitch_tiles."""
    gate = PAIRING_GATE * contact_spacing(points)
    pairs, rejected = [], []
    for i, j, box in overlapping_pairs(centers, fovs):
        seen, ia, ib = seen_pairs(points[i], points[j] - predicted_shift(guide, i, j), gate)
        if len(ia) >= max(min_matched, MIN_AGREEMENT * seen):
            fit = fit_overlap(points[i][ia], points[j][ib], outlier_factor=outlier_factor)
            pairs.append(PairResult(i, j, box, ia, ib, fit))
        else:
            rejected.append(RejectedPair(i, j, box, seen, len(ia), failed=seen >= min_matched))
    return solved_stitching(len(centers), pairs, rejected, label)


@dataclass
class OverlapCheck:
    i: int
    j: int
    agreement: float  # of the contacts both images should see, the share of the image with fewer that pair up
    offset_nm: float  # length of B − A of those pairs at the placement (robust fit, fit_overlap), nm; NaN: no pairs
    better: bool      # another shift of tile j against tile i is clearly better (placement_options, clearly_better)
    lines_up: bool    # agreement >= MIN_AGREEMENT, no better shift, and offset_nm <= the tolerance


def overlap_checks(points: list[np.ndarray], centers: np.ndarray, fovs: np.ndarray, corrections: np.ndarray,
                   tolerance_nm: float, search_nm: float, outlier_factor: float = 3.0,
                   min_matched: int = 5, by_fit: bool = False) -> list[OverlapCheck]:
    """Whether the overlaps line up at the placement `corrections` ((n_tiles, 2), e.g. StitchResult.corrections),
    whatever paired them (D137). points: per tile, contact centres in mask nm at the nominal placement; centers, fovs:
    (n_tiles, 2), nm.

    Every overlap of two placed tiles is checked: the contacts each image should see of the other, paired within
    PAIRING_GATE times contact_spacing (seen_pairs): wide against the noise, well below half the pitch, so a contact
    never pairs with its neighbour. agreement counts the pairs per contact of the image with fewer, so contacts one
    image failed to detect do not count. An image placed wrong by less than the gate shows in the offset, one placed
    wrong by more in the agreement. The agreement is also compared with that of the other shifts of tile j against
    tile i (up to search_nm from where it is, placement_options): one clearly better (ties) means the overlap does
    not line up even if most of its contacts pair, e.g. an image placed a whole pitch off where the pattern does not
    fully repeat (D140). By a whole pitch on a pattern that repeats it lines up: every such shift ties, so this check
    cannot see it, though it is a stitching failure (the overlap merges different contacts, D191). by_fit (stitching method fingerprint, D144): the other shifts are compared as that method
    chooses, by their residual first (clearly_better), so a contact row cut by an image frame, which can leave a
    contact or two of the true shift without a partner, does not outvote it. Overlaps where either image has fewer
    than min_matched such contacts (e.g. corners) are not checked.
    """
    gate = PAIRING_GATE * contact_spacing(points)
    checks = []
    for i, j, box in overlapping_pairs(centers, fovs):
        if np.isnan(corrections[[i, j]]).any():
            continue
        a, b = points[i] + corrections[i], points[j] + corrections[j]
        seen, ia, ib = seen_pairs(a, b, gate)
        if seen < min_matched:
            continue
        agreement = len(ia) / seen
        offset = (float(np.linalg.norm(fit_overlap(a[ia], b[ib], outlier_factor=outlier_factor).shift)) if len(ia)
                  else np.nan)
        shared = {(i, j): points_in_box(points[i], box, margin=gate), (j, i): points_in_box(points[j], box, margin=gate)}
        options = placement_options(points, corrections, [i], j, shared, search_nm, gate, min_matched, by_fit)
        here = (fitted_placement(points, corrections, [i], j, corrections[j], gate) if by_fit  # with its residual
                else Placement(corrections[j], len(ia), seen))
        better = clearly_better(options, here, by_fit)
        lines_up = agreement >= MIN_AGREEMENT and not better and offset <= tolerance_nm
        checks.append(OverlapCheck(i, j, agreement, offset, better, lines_up))
    return checks


def stitch_ties(points: list[np.ndarray], stitch: StitchResult) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per used pair of stitch, (a, b): its inlier contacts (overlap_fit) at nominal placement in
    tile i and in tile j, (K, 2) mask nm each."""
    return [(points[p.i][p.ia[p.fit.inliers]], points[p.j][p.ib[p.fit.inliers]]) for p in stitch.pairs]


def stitch_tiles_affine(points: list[np.ndarray], centers: np.ndarray, stitch: StitchResult) -> np.ndarray:
    """Per-tile affines (n_tiles, 3, 3), nominal mask nm -> stitched (stitching.solve_tile_affines).

    Uses the pairs and tie contacts of the translation stitching `stitch` of the same points
    (stitch_tiles: its used pairs and their inlier contacts), so both stitchings see the same ties
    and differ only in the tile model. The same tiles are left out (NaN).
    """
    return solve_tile_affines(len(points), [(p.i, p.j) for p in stitch.pairs], stitch_ties(points, stitch), centers)


def stitch_tiles_rigid(points: list[np.ndarray], centers: np.ndarray, stitch: StitchResult) -> np.ndarray:
    """Per-tile translation + rotation (n_tiles, 3, 3), nominal mask nm -> stitched
    (stitching.solve_tile_rigid), from the pairs and tie contacts of the translation stitching
    `stitch` of the same points, like stitch_tiles_affine. The same tiles are left out (NaN)."""
    return solve_tile_rigid(len(points), [(p.i, p.j) for p in stitch.pairs], stitch_ties(points, stitch), centers)


def pair_residuals(points: list[np.ndarray], stitch: StitchResult, corrections: np.ndarray) -> list[np.ndarray]:
    """Per used pair of stitch, (K, 2) T_i(a) − T_j(b), nm, of its tie contacts (stitch_ties) after
    the corrections: shifts (n_tiles, 2) or affines (n_tiles, 3, 3). ~0 = the tiles agree."""
    return [apply_correction(a, corrections[p.i]) - apply_correction(b, corrections[p.j])
            for p, (a, b) in zip(stitch.pairs, stitch_ties(points, stitch))]


def tie_residuals(points: list[np.ndarray], stitch: StitchResult, corrections: np.ndarray) -> np.ndarray:
    """(K, 2) the residuals of all pairs together (pair_residuals)."""
    parts = pair_residuals(points, stitch, corrections)
    return np.concatenate(parts) if parts else np.empty((0, 2))


def residual_summary(points: list[np.ndarray], stitch: StitchResult, corrections: np.ndarray,
                     centers: np.ndarray) -> dict:
    """How well the tiles agree after a stitching: the RMS length (nm) of the tie residuals
    (pair_residuals) of the overlaps within stripes ("vertical" pairs), between stripes ("horizontal")
    and of all overlaps, the largest residual, and the number of overlaps of each kind."""
    residuals = pair_residuals(points, stitch, corrections)
    kinds = np.array([pair_kind(centers, p.i, p.j) for p in stitch.pairs])

    def rms(selected):
        parts = [r for r, chosen in zip(residuals, selected) if chosen]
        return float(np.sqrt((np.concatenate(parts) ** 2).sum(axis=1).mean())) if parts else np.nan

    every = np.ones(len(kinds), bool)
    return {"within stripes RMS (nm)": rms(kinds == "vertical"), "between stripes RMS (nm)": rms(kinds == "horizontal"),
            "all overlaps RMS (nm)": rms(every),
            "largest (nm)": float(max((np.linalg.norm(r, axis=1).max() for r in residuals if len(r)), default=np.nan)),
            "overlaps within stripes": int((kinds == "vertical").sum()),
            "overlaps between stripes": int((kinds == "horizontal").sum())}


def pair_kind(centers: np.ndarray, i: int, j: int) -> str:
    """"vertical" (one image above the other, e.g. within a stripe), "horizontal" (side by side,
    between stripes) or "corner", from the tile centres."""
    step = np.abs(centers[j] - centers[i])
    if step[1] > 2 * step[0]:
        return "vertical"
    return "horizontal" if step[0] > 2 * step[1] else "corner"


STRIPE_BREAK = 10.0  # a jump between stripes is at least this many times the largest x scatter within a stripe


def tile_stripes(centers: np.ndarray, image_centers: np.ndarray | None = None) -> np.ndarray:
    """(n_tiles,) stripe of each tile, 0 for the smallest x. Tiles of one stripe share their centre x up to the
    stage scatter (metadata: equal up to rounding, user); neighbouring stripes are one step apart (tile width −
    overlap, whatever the overlap). So the gaps between the sorted centre x are small (scatter) or large (a new
    stripe): the stripes break at the largest ratio between two consecutive sorted gaps (gaps below 1 nm taken as
    1 nm: equal x), if that ratio is at least STRIPE_BREAK; otherwise all tiles are one stripe.
    image_centers: the exact image centres (contour CSVs: DesignX_Add − DesignX), used instead of centers when
    every tile has one: centres of contact bounding boxes vary by up to a pitch within a stripe, which split
    stripes on the contour-CSV test data."""
    if image_centers is not None and np.isfinite(image_centers).all():
        centers = image_centers
    order = np.argsort(centers[:, 0])
    gaps = np.diff(centers[order, 0])
    sorted_gaps = np.sort(np.maximum(gaps, 1.0))
    ratio = sorted_gaps[1:] / sorted_gaps[:-1]
    if len(ratio) and ratio.max() >= STRIPE_BREAK:
        new_stripe = gaps > sorted_gaps[np.argmax(ratio)]
    else:
        new_stripe = np.zeros(len(gaps), bool)
    stripe = np.empty(len(centers), int)
    stripe[order] = np.concatenate([[0], np.cumsum(new_stripe)])
    return stripe


TURN_DEGREES = 45.0  # measured_stripes: a step this far or further from a stripe's direction ends the stripe
SCATTER = 0.1  # measured_stripes: a step's part along an axis below this fraction of the image size there is scatter


def stripe_step(step: np.ndarray, size: np.ndarray) -> np.ndarray:
    """(2,) the step between two image centres, nm, with its part along x or y set to 0 where it is below SCATTER of
    the image size along that axis (the stage's scatter, not a move)."""
    return np.where(np.abs(step) < SCATTER * size, 0.0, step)


def measured_stripes(centers: np.ndarray, sizes: np.ndarray, order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The stripes as measured (D192): (stripe of each tile (n_tiles,), numbered in the order measured; direction
    of each stripe (n_stripes, 2), a unit vector with its larger component positive).
    order: the measurement order of the tiles (the file numbers). Walking the tiles in that order, the next tile
    continues the current stripe when its step (stripe_step) goes the same way as the stripe, less than
    TURN_DEGREES from the stripe's direction, or is scatter only (0); otherwise it starts a new stripe. A stripe's
    direction is set by its first step, which must go to a tile whose field overlaps the one before; later steps
    need not (a missing image does not end a stripe). So a turn (the sideways step of a serpentine, a corner of a
    frame) or a jump back (the return of a forward-only raster) ends a stripe. A stripe of one tile takes the
    direction of the stripe measured before it, else of the next, else y."""
    tiles = np.argsort(order, kind="stable")
    stripe = np.zeros(len(centers), dtype=np.int64)
    headings = [None]  # per stripe, its first step as measured (unit vector), None until it has one
    turn = np.cos(np.radians(TURN_DEGREES))
    for before, k in zip(tiles[:-1], tiles[1:]):
        step = stripe_step(centers[k] - centers[before], sizes[before])
        length = np.linalg.norm(step)
        if length == 0:  # scatter only: the same place, the same stripe
            pass
        elif headings[-1] is None and overlap_box(centers[before], sizes[before], centers[k], sizes[k]) is not None:
            headings[-1] = step / length  # the stripe's first step
        elif headings[-1] is None or step @ headings[-1] <= turn * length:  # a turn or a jump: k starts a stripe
            headings.append(None)
        stripe[k] = len(headings) - 1
    known = [k for k, h in enumerate(headings) if h is not None]
    direction = np.tile([0.0, 1.0], (len(headings), 1))
    for k in range(len(headings)):  # one tile: the stripe before it, else the next, else y
        source = max((j for j in known if j <= k), default=min(known, default=None))
        if source is not None:
            direction[k] = headings[source]
    largest = direction[np.arange(len(direction)), np.abs(direction).argmax(axis=1)]
    return stripe, direction * np.where(largest < 0, -1.0, 1.0)[:, None] + 0.0  # + 0.0: no -0.0


def measured_pairs(centers: np.ndarray, sizes: np.ndarray, order: np.ndarray) -> set:
    """Tile pairs (i, j), i < j, measured one after the other (consecutive in `order`, the file numbers) whose fields
    overlap (D192): for stitch_tiles(only_pairs=...) and the guide of measurement order first. On a complete
    serpentine the same pairs as measurement_pairs."""
    tiles = np.argsort(order, kind="stable")
    return {(int(min(a, b)), int(max(a, b))) for a, b in zip(tiles[:-1], tiles[1:])
            if overlap_box(centers[a], sizes[a], centers[b], sizes[b]) is not None}


def stripe_groups(stripe: np.ndarray, direction: np.ndarray, overlaps) -> tuple[np.ndarray, np.ndarray]:
    """The groups of stripes lying side by side (D192): stripes parallel (directions less than TURN_DEGREES apart)
    whose images overlap, taken transitively. (group of each stripe (n_stripes,), numbered by their first stripe;
    direction of each group (n_groups, 2): that of its stripe with the most tiles, the first of them on a tie).
    stripe: per tile (measured_stripes); direction: per stripe; overlaps: the tile pairs (i, j) whose fields
    overlap (tile_neighbours). A serpentine or a raster is one group; a cell frame a group per edge."""
    n = len(direction)
    linked = np.zeros((n, n), bool)  # stripes with overlapping images
    for i, j in overlaps:
        linked[stripe[i], stripe[j]] = linked[stripe[j], stripe[i]] = True
    linked &= np.abs(direction @ direction.T) > np.cos(np.radians(TURN_DEGREES))  # and parallel
    group = np.full(n, -1, dtype=np.int64)
    for first in range(n):  # every stripe not yet in a group starts the next one, with all it links to
        if group[first] < 0:
            found, todo = group.max() + 1, [first]
            while todo:
                s = todo.pop()
                if group[s] < 0:
                    group[s] = found
                    todo.extend(np.flatnonzero(linked[s] & (group < 0)))
    return group, group_directions(group, stripe, direction)


def group_directions(group: np.ndarray, stripe: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """(n_groups, 2) the direction of each group of stripes side by side (group: per stripe, stripe_groups): that of
    its stripe with the most tiles, the first of them on a tie. stripe: per tile; direction: per stripe."""
    tiles = np.bincount(stripe, minlength=len(direction))
    longest = [np.flatnonzero(group == g)[np.argmax(tiles[group == g])] for g in range(group.max() + 1)]
    return direction[longest]


def stripe_boxes(centers: np.ndarray, fovs: np.ndarray, stripe: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(low, high), each (n_stripes, 2): the box (x and y, nm) covered by the fields (centres, sizes) of each
    stripe's tiles (stripe: per tile)."""
    stripes = range(stripe.max() + 1)
    low = np.array([(centers[stripe == s] - fovs[stripe == s] / 2).min(axis=0) for s in stripes]).reshape(-1, 2)
    high = np.array([(centers[stripe == s] + fovs[stripe == s] / 2).max(axis=0) for s in stripes]).reshape(-1, 2)
    return low, high


def contact_stripes(xy_nm: np.ndarray, centers: np.ndarray, fovs: np.ndarray, stripe: np.ndarray) -> np.ndarray:
    """(N, n_stripes) bool: whether each contact (x, y, nm) lies in the box of each stripe (stripe_boxes). A
    contact in the overlap of two stripes is in both; one outside every stripe is put in the nearest box."""
    low, high = stripe_boxes(centers, fovs, stripe)
    x, y = xy_nm[:, :1], xy_nm[:, 1:]
    inside = (x >= low[:, 0]) & (x <= high[:, 0]) & (y >= low[:, 1]) & (y <= high[:, 1])
    outside = np.flatnonzero(~inside.any(axis=1))
    if len(outside):  # few: their distance to every box
        beyond = np.maximum(np.maximum(low - xy_nm[outside, None], xy_nm[outside, None] - high), 0.0)
        inside[outside, np.argmin(np.linalg.norm(beyond, axis=2), axis=1)] = True
    return inside


def measurement_pairs(centers: np.ndarray, stripe: np.ndarray, first_upward: bool = True) -> set:
    """Tile pairs (i, j), i < j, measured one after the other in a serpentine scan: the stripes are
    measured in order of x, alternately upward and downward (the first from its bottom if
    first_upward), so the consecutive images are the neighbours within a stripe and, between stripe
    s and s + 1, the image where s ends and the one where s + 1 starts (both at the top after an
    upward stripe, both at the bottom after a downward one)."""
    pairs, ends = set(), []
    for s in range(stripe.max() + 1):
        tiles = np.flatnonzero(stripe == s)
        tiles = tiles[np.argsort(centers[tiles, 1])]  # bottom to top
        pairs |= {(min(a, b), max(a, b)) for a, b in zip(tiles[:-1], tiles[1:])}
        ends.append((tiles[0], tiles[-1]))
    for s in range(len(ends) - 1):
        upward = (s % 2 == 0) == first_upward
        a, b = (ends[s][1], ends[s + 1][1]) if upward else (ends[s][0], ends[s + 1][0])
        pairs.add((min(a, b), max(a, b)))
    return {(int(i), int(j)) for i, j in pairs}


def stripe_directions(centers: np.ndarray, stripe: np.ndarray, order: np.ndarray) -> list[bool | None]:
    """Per stripe, whether it was measured upward: its last image in measurement order (`order`, e.g. the file
    numbers) lies higher than its first. None for a stripe of one image."""
    directions = []
    for s in range(stripe.max() + 1):
        tiles = np.flatnonzero(stripe == s)
        if len(tiles) < 2:
            directions.append(None)
            continue
        first, last = tiles[np.argmin(order[tiles])], tiles[np.argmax(order[tiles])]
        directions.append(bool(centers[last, 1] > centers[first, 1]))
    return directions


def tile_neighbours(centers: np.ndarray, fovs: np.ndarray) -> list[tuple[int, int]]:
    """(i, j) pairs of tiles whose fields of view overlap (corners included), for
    design_errors(neighbours=...)."""
    return [(i, j) for i, j, _ in overlapping_pairs(centers, fovs)]


def tile_boxes_from_points(points: list[np.ndarray], margin_nm: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Per tile, the centre and size (n_tiles, 2 each, mask nm) of the bounding box of its points,
    grown by margin_nm on every side.

    For tiles without a known centre and FOV, e.g. contour CSVs in mask coordinates; passed to
    stitch_tiles as centres and FOVs. Without a margin, two neighbours that share only ONE row
    (or column) of contacts get boxes that just touch or, with a few nm of file offset, miss each
    other, and the pair is lost; a margin of about the match gate keeps it. Contacts that the
    margin adds to an overlap box find no partner and are harmless. Every tile needs at least one
    point (leave empty tiles out first).
    """
    empty = [k for k, p in enumerate(points) if len(p) == 0]
    if empty:
        raise ValueError(f"Tiles without points (leave them out): {empty}")
    lows = np.array([p.min(axis=0) for p in points]).reshape(-1, 2) - margin_nm
    highs = np.array([p.max(axis=0) for p in points]).reshape(-1, 2) + margin_nm
    return (lows + highs) / 2, highs - lows


def stitch_design(
    tiles: list[TileResult],
    max_match_nm: float = 25.0,
    outlier_factor: float = 3.0,
    min_matched: int = 5,
) -> StitchResult:
    """Stitch the per-tile design files exactly like the SEM tiles (translation per tile).

    The same contact drawn in two neighbouring .oas files should sit at the same mask position;
    where it does not, the files are offset against each other. Tiles whose design tone was
    flagged are left out (their correction is NaN, reported as not stitched).
    """
    points = [t.design_points_nm() if t.design.ok else np.empty((0, 2)) for t in tiles]
    centers = np.array([t.center_nm for t in tiles])
    fovs = np.array([t.fov_nm for t in tiles])
    return stitch_tiles(points, centers, fovs, max_match_nm, outlier_factor, min_matched, label="design")


def _warn_about_failures(result: StitchResult, label: str):
    """Incomplete only if tiles were left without a position; overlaps not matched alone are left out of the solve,
    and every tile is still placed through its other overlaps (D109)."""
    failed = [(r.i, r.j, r.matched) for r in result.rejected if r.failed]
    if len(result.unplaced):
        warnings.warn(
            f"{label} stitching incomplete: {len(result.unplaced)} tile(s) could not be stitched (NaN correction): "
            f"{result.unplaced.tolist()}; {len(failed)} overlapping pair(s) did not match "
            f"(tile i, tile j, matched contacts): {failed}",
            stacklevel=3,
        )
    elif failed:
        warnings.warn(
            f"{label} stitching: every tile stitched; {len(failed)} overlapping pair(s) did not match and are left "
            f"out (tile i, tile j, matched contacts): {failed}",
            stacklevel=3,
        )
