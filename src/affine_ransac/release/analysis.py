"""The release's analysis of one folder (docs/SPEC.md D77): only what the Stitching and the Registration tabs show.
No drift corrections; the in-image map only on request (D141).

Steps: load the tiles (images: detection + design; contour CSVs: the paired centres), the stripes as measured
(measured_scan, D192: from the file numbers, whichever way they run), with settings.in_image_correction
remove the distortion shared by all images from the SEM centres (D53), stitch the SEM and the
design (translation per tile; settings.stitch_method), the error of every contact (measured SEM − design)
at the stitched placement (images: paired where the stitching put them, D143), merged over the overlaps, then the
calibration (settings.calibration, D195): the moving-window affine along the stripes' direction of travel
(fitted_moving_window, D192), per group of stripes lying side by side, or with settings.moving_window_per_stripe each
stripe on its own, every image corrected by its own stripe's windows (D123); or one RANSAC affine for the whole run on
the stitched contacts as they are (ransac_calibration).
progress(fraction, stage) reports how far the run is, 0..1, for the status bar.

The store (release/store.py, D193): an image stored with the key of what its extraction would be sent is read from
it instead of extracted again. The calibration (calibrated) is split from the rest, so that when only its parameters
change (calibration_only) the run shown is calibrated again on its own contacts (recalibrated), nothing read or
stitched again. An area of the run (areas.Area, D228) is calibrated the same way on its contacts alone
(calibrated_area), for the Registration tab.

For the Stitching tab's placement Stitched + affine (D142): each tile's moving-window affine (tile_affines).

On request (the Contact size tab, hidden unless turned on): an image run keeps its loaded tiles in memory
(keep_tiles), and measure_contact_sizes measures the area, xCD and yCD of every contact on them. For display on
request: the SEM images (read_display_images), the design pattern (read_design_images) and every contact's contour
from the detection and after refinement (read_contours).

A run that stitched the tiles but measured too few contacts raises AnalysisFailed, which carries what was found
(the stitching, every tile's centres) and why each tile was not measured, so the app can show it.

Pattern contours (D155, D156): the images are stitched by their contours (stitch_by_contours), their .oas clips
stitched by their outlines and their outlines joined across the clips (D215), each image's design placed on its
contours (placed_on_design, D207), every pattern measured once from every image that sees it, a long one in pieces
(D216), and those measured both ways calibrated as contacts are.
Without a design clip the run stops after the stitching, as an AnalysisFailed marked stitched_only.
Horizontal L/S (D170) stitches and calibrates the heights of closed line and space contours.

Pins (release/pins.py, D196; image folders of contacts only): the images aligned by hand start the SEM stitching from
their stage positions moved by their pins' offsets (stitch_pinned), so every stitching method, the reference
stitched in measurement order, the slipped-pair check and the guide start from there; the corrections are then told
from the stage positions again.
"""

import hashlib
import re
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.spatial import cKDTree

from affine_ransac import __version__
from affine_ransac.features.canny import CANNY
from affine_ransac.analysis import (ALL_AT_ONCE, BY_IMAGE, CALIBRATIONS, CONTOUR_SETTINGS, CONTOUR_STITCHINGS,
                                   HORIZONTAL_LS, RANSAC_AFFINE,
                                   ContactSizes, Settings, any_shape_options, check_image_records, check_settings,
                                   checked_overlaps, contour_options, detect_layer, helper_pool, in_image_map,
                                   load_image_tiles, merged_contact_sizes, only_layer, placement_guide, placement_text,
                                   report_stitching, tile_options, uses_design_side, uses_edge_noise,
                                   uses_edges_before_denoise, uses_inner_contours, uses_smoothing)
from affine_ransac.contour_compute import computing, current
from affine_ransac.contour_islands import AllAtOnce, placed_all_at_once
from affine_ransac.contour_stitching import EdgePoints, edge_points, overlap_distances, placed_by_contours
from affine_ransac.contour_design import FRAME_PX, DesignPlacement, clip_tone, design_edges, design_offsets, placed_clips
from affine_ransac.contour_units import (MIN_OUTLINE_PAIRS, PIECE, TOGETHER, WHOLE, JoinedOutlines, UnitFits, Units,
                                         design_units, joined_outlines, measured_units, unit_observations)
from affine_ransac.contour_memory import bounded_results, clip_workers, contour_workers
from affine_ransac.fitting.moving_window import (AXIS_TOLERANCE, MovingWindowResult, corrected, mean_per_contact,
                                                 moving_window_affine, moving_window_per_group,
                                                 moving_window_per_stripe, one_way, one_way_residuals)
from affine_ransac.fitting.ransac import ransac_affine_steps, ransac_result
from affine_ransac.geometry.affine import TERMS, report_terms, told_terms
from affine_ransac.geometry.frames import pixel_to_tile_nm, tile_nm_to_pixel
from affine_ransac.geometry.polygon import polygon_centroid
from affine_ransac.intrafield import IntrafieldMap, correct_points
from affine_ransac.io.design import contact_outlines, drawn_shapes, layers_with_shapes, list_layers, load_layout
from affine_ransac.machine import MachineLoad, memory_gb
from affine_ransac.io.contour_csv import read_contour_folder
from affine_ransac.io.sem_image import load_sem_image
from affine_ransac.pipeline import (StitchResult, TileResult, design_outlines, design_shapes_px, find_contours,
                                    group_directions,
                                    measured_pairs, measured_stripes, measurement_pairs, outlines_inside_frame,
                                    process_tile, stitch_design, stitch_image_by_image, stitch_tiles,
                                    stripe_directions, stripe_groups, tile_boxes_from_points, tile_neighbours,
                                    tile_stripes)
from affine_ransac.registration import (MIN_FOLLOWED, DesignErrors, MergedErrors, design_errors,
                                        design_errors_after_stitching, merge_observations, offset_steps,
                                        paired_errors)
from affine_ransac.release import horizontal_ls
from affine_ransac.release.areas import Area
from affine_ransac.release.pins import Pin, cover_text, offset_text, pin_offsets, pin_sources
from affine_ransac.stitching import placement_corrections
from affine_ransac.step_log import StepLog, timed

# Raised by one whenever the same folder and parameters would give other numbers than before (docs/SPEC.md,
# "Versions and run files"; tests/test_release_versions.py holds the results of each number). A saved run of a
# lower number is shown as outdated.
ANALYSIS = 19  # 4: edge refinement at the mid-level (D122); 5: refinement none (was stitch_refined off) chooses the
              # design tone with the detected centres too (D124); 6: image by image places by agreement (D138); 7:
              # and pairs its overlaps within a quarter of the contact spacing, using those that line up (D139); 8:
              # the design pairs chosen where the stitching put the images (D143); 9: the in-image correction is
              # always the formula, the node map removed (D146); 10: ten x slices per horizontal L/S band (D171);
              # 11: stripes from the measurement order, windows along the direction of travel, per group of stripes
              # side by side, a window of fewer than 3 contacts skipped (D192); 12: the stitching by contours
              # sums its searches in whole numbers, the same on the CPU and on any GPU (D214); 13: pattern contours
              # measured once from every image that sees them, a long pattern in pieces, the clips' outlines joined
              # (D216); 14: and the pieces measured one way only calibrated too, as one value each (D217); 15: by
              # the RANSAC affine too (D218); 16: the images stitched by their contours all at once (D220); 17: and the
              # design clips by their outlines (D220); 18: one image after the other, and an image on its design clip, no
              # longer lose the right place to the pixel grid (D221); 19: with a GPU, pattern contours are placed on
              # the design all images at once (D223)
DEFAULTS = Settings(max_match_nm=100.0)  # the release's defaults, where they differ from the research app's
# The settings a user can change (Parameters dialog), per kind of folder. The others keep their defaults. The
# contact layer is not one of them: it is detected in the .oas files (detect_layer); nor is first_stripe_upward:
# it is detected from the file numbers, which follow the measurement order (user; scan_direction).
COMMON = ["max_match_nm", "design_max_match_nm", "outlier_factor", "min_matched", "group_radius_nm", "row_gap_nm",
          "moving_window_um", "moving_step_um", "moving_window_per_stripe", "calibration", "stitch_method",
          "overlap_tolerance_nm", "in_image_correction", "in_image_order"]
PARAMETERS = {"contour CSV": COMMON + ["tile_margin_nm"],
              "images": COMMON + ["pattern"] + list(CONTOUR_SETTINGS) + ["canny_high", "canny_low_ratio",
                                                                        "min_length_px", "inner_contours",
                                                                        "inner_from_design",
                                                                        "edges_before_denoise", "max_edge_noise_px",
                                                                        "smooth_window", "design_search_nm",
                                                                        "design_tolerance_nm", "corner_margin_nm",
                                                                        "piece_nm",
                                                                        "min_match_fraction", "realign",
                                                                        "contour_stitching", "coarse_search_px"]}
LOAD_SHARE = 0.8  # fraction of the progress bar for loading the tiles (images: by far the longest step)
DESIGN_SHARE = 0.9  # pattern contours: where the progress bar stands when the design is placed on the contours
CALIBRATION_SHARE = 0.97  # pattern contours: and when the calibration starts
IMAGE_BUDGET_PX = 4e8  # SEM images shown on request: at most this many pixels in memory (~400 MB)
IMAGE_READERS = 4  # and how many of them are read at a time
# The parameters that only the calibration reads (D193): when they alone change, only the calibration is redone
CALIBRATION = ("moving_window_um", "moving_step_um", "moving_window_per_stripe", "calibration")
# The RANSAC affine's threshold τ and seed: the research pipeline's (Settings' defaults; τ = 0.5 nm, fixed), never a
# parameter of MaskReg nor read from a run's settings (D195)
RANSAC_THRESHOLD_NM, RANSAC_SEED = DEFAULTS.ransac_threshold_nm, DEFAULTS.ransac_seed
RANSAC_REPORT_S = 0.2  # the RANSAC affine reports its progress (where Cancel stops it) at most this often


@dataclass
class Observations:
    """Every tile's contacts paired with its design where the stitching put them: what the calibration takes besides
    the merged contacts (D193). Kept with the run, so that a change of the calibration's parameters alone redoes only
    the calibration."""
    tile: np.ndarray       # (N,) the tile of each observation
    sem_nm: np.ndarray     # (N, 2) its stitched SEM centre, mask nm
    design_nm: np.ndarray  # (N, 2) its stitched design centre, mask nm
    # (N, 2) pattern contours (D217): the one way its pattern is measured (unit vector, its larger component positive),
    # NaN rows: both ways; empty: every observation both ways (every other run, every run saved before)
    across: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))


@dataclass
class LoadedTiles:
    """What measuring the contact sizes needs from an image run: its loaded tiles and how their contacts were
    merged. Kept in memory only when asked (analyse_folder keep_tiles; the tiles hold their images), never saved."""
    tiles: list[TileResult]
    observations: DesignErrors  # every tile's contacts paired with its design
    contacts: MergedErrors      # the observations merged into the result's contacts (same rows)


@dataclass
class ReleaseResult:
    folder: str
    kind: str                         # "contour CSV" or "images"
    settings: Settings
    tile_ids: list[str]
    centers: np.ndarray               # (n_tiles, 2) tile centres, mask nm
    sizes: np.ndarray                 # (n_tiles, 2) tile sizes (images: FOV), nm
    stripe: np.ndarray                # (n_tiles,) stripe of each tile, numbered in the order measured (measured_scan,
                                      # D192; runs before: 0 = smallest x, pipeline.tile_stripes)
    sem_points: list[np.ndarray]      # per tile, SEM centres at the nominal placement, mask nm (the in-image map
                                      # removed, if intrafield): what was stitched
    design_points: list[np.ndarray]   # per tile, design centres at the nominal placement, mask nm
    stitch: StitchResult              # SEM stitching
    design_stitch: StitchResult
    sem_nm: np.ndarray                # (M, 2) merged contacts, stitched SEM, mask nm
    design_nm: np.ndarray             # (M, 2) merged contacts, stitched design, mask nm
    moving: MovingWindowResult | None  # residuals: G_w(SEM) − design per contact (None: a failed run)
    image_paths: list[str]            # per tile its SEM image ([] for contour CSVs), shown on request
    log: list[str]
    oas_paths: list[str] = field(default_factory=list)  # per tile its .oas ("" if none; [] for contour CSVs)
    # (n_tiles, 2) mask position of each .oas file's (0, 0) at the nominal placement: the tile centre, or for
    # realigned tiles (settings.realign) where the file itself sits, stitched (its contacts are not that tile's)
    oas_centers: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    contact_sizes: ContactSizes | None = None  # images, once measured (measure_contact_sizes); saved
    tiles: LoadedTiles | None = None           # images run with keep_tiles; not saved
    version: str = __version__                 # the MaskReg that made the run ("": one before versions were saved)
    analysis: int = ANALYSIS                   # and its ANALYSIS (0: before they were saved)
    # SEM overlaps (i, j) the stitching got wrong (stitch_sem): fitted more than max_match_nm from the shift the
    # stitching in measurement order predicts (paired one contact row off?), or, image by image, not lining up where
    # the stitching placed their images (D137); None: a run saved before this was kept (D109)
    slipped: list[tuple[int, int]] | None = field(default_factory=list)
    # the in-image distortion map removed from sem_points (settings.in_image_correction, D141); None: not removed
    intrafield: IntrafieldMap | None = None
    # horizontal L/S: the CD of every centre, line or space (D182); saved. None: other patterns, or a run before D182
    line_space_cd: horizontal_ls.LineSpaceCD | None = None
    # the areas the user drew (D190): what the Registration tab can calibrate and show on its own (calibrated_area,
    # D228); saved, kept by a restarted analysis
    areas: list[Area] = field(default_factory=list)
    # (n_stripes, 2) unit vector along each stripe, its larger component positive (D192); empty: every stripe along y
    # (runs saved before)
    stripe_direction: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    # (n_tiles,) the group of stripes lying side by side of each tile (pipeline.stripe_groups, D192), whose windows
    # correct it unless fitted per stripe; empty: not known (horizontal L/S, runs saved before)
    group: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # what the calibration takes besides the merged contacts (D193): the observations, and per contact (rows of sem_nm)
    # the observations it merges; saved. None: a run saved before, whose calibration cannot be redone alone
    observations: Observations | None = None
    members: list[np.ndarray] | None = None
    # a test run on part of an image folder (D194): how many images the folder has (image_paths: those analysed);
    # never saved (cache.save_cache refuses it). 0: a run of the whole folder
    part_of: int = 0
    # the run file this run was opened from by itself (File > Open run file, D227; cache.load_run_file): it is saved back
    # there, never as the folder's saved run; not saved. "": a run of its folder
    run_file: str = ""
    # never saved (cache.save_cache refuses it): a test run (D194), or a run made again from an opened run file (D227)
    unsaved: bool = False
    # the images aligned by hand (D196): where the SEM stitching started them; saved, kept by every restart. Those whose
    # image is not in the run, and all of them in a run they are not for (pins_not_for), are kept, not applied
    pins: list[Pin] = field(default_factory=list)
    # pattern contours with the inner side from the design (D199): per tile its .oas ("" if none), so that Load
    # contours finds the contours the run used; not saved: a saved run takes its oas_paths (cache.read_run, D209)
    contour_clips: list[str] = field(default_factory=list)
    # pattern contours (D207): per tile its offset SEM − design where the two stitchings put them, nm (NaN: not placed
    # on its design); empty: other patterns, a contour run not compared with the design, or a run before D207; saved
    # (D209). A contour run's contacts (sem_nm, design_nm, ...) are its patterns: the units measured both ways, whole
    # patterns and pieces of longer ones (contour_units.unit_observations, D216)
    design_offsets: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    # (M, 2) pattern contours (D217): per contact the one way it is measured (a piece of a line: across it; unit
    # vector, its larger component positive), NaN rows: both ways. Such a contact's sem_nm is its design_nm moved along
    # that way only: its place along the other way is not known, and nothing reads it as measured. Empty: every contact
    # measured both ways (every other run, every run saved before); saved
    across: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))

    @property
    def horizontal_ls(self) -> bool:
        return self.kind == "images" and self.settings.pattern == HORIZONTAL_LS


class AnalysisFailed(RuntimeError):
    """A run that stopped after the stitching. result: what was found up to there (tiles, centres, stitchings; no
    contacts, moving None), to show on the Stitching tab, never saved; not_measured: tile index -> why no error
    was computed for that tile (registration.design_errors_after_stitching)."""

    def __init__(self, message: str, result: ReleaseResult, not_measured: dict[int, str],
                 stitched_only: bool = False):
        """stitched_only: nothing failed; the run ends after the stitching because the rest is not built for its
        pattern (contours, D156)."""
        super().__init__(message)
        self.result, self.not_measured, self.stitched_only = result, not_measured, stitched_only


def analyse_folder(folder, kind: str, settings: Settings, records: list | None = None,
                   log: Callable[[str], None] = print,
                   progress: Callable[[float, str], None] = lambda fraction, stage: None,
                   keep_tiles: bool = False, detailed_log: bool = False,
                   pool: ProcessPoolExecutor | None = None, store=None, pins: list[Pin] | tuple = (),
                   gpus: int = 0) -> ReleaseResult:
    """Analyse a folder of this kind. records: the image folder's tiles (io/metadata.read_tile_index).
    keep_tiles: an image folder's result keeps its tiles in memory (result.tiles), to measure the contact sizes.
    detailed_log: an image folder's tile loading logs every tile, worker and wait (load_image_tiles detailed, D149).
    pool: the worker processes to load the tiles in, left running (high-performance mode, D151); None: new ones.
    store: the store of every image's extraction (release.store.Store, D193; images only): what is stored with the key
    of what it would be sent is read from it, the rest extracted and stored; horizontal L/S does not use it. None:
    every image extracted, nothing stored. pins: the images aligned by hand (D196): an image folder of contacts starts
    their SEM stitching from there (stitch_pinned); kept in the result (a failed one's too) in any run.
    gpus: how many GPUs do the searches of a pattern-contours run's stitching (D214; 0: the CPU, on its threads;
    contour_compute.ALL_GPUS: every one found; more than found, or none usable: those found, and the log says so).
    This PC's choice, not a setting of the run: the images are stitched the same on any of them. With a GPU they are
    placed on the design all at once, not one after the other, so the patterns' errors differ a little from those of a
    run without one (D223)."""
    s = settings
    lines = []
    pins = list(pins)

    def record(text: str):
        lines.append(text)
        log(text)

    check_settings(s, kind)
    if s.calibration not in CALIBRATIONS:  # a release setting (D195), so not among those check_settings checks
        raise ValueError(f"Invalid settings: calibration must be one of {CALIBRATIONS} (is {s.calibration!r})")
    if kind == "images" and s.coarse_search_px < 1:  # a release setting too (D213)
        raise ValueError(f"Invalid settings: coarse_search_px must be >= 1 (1: off) (is {s.coarse_search_px})")
    if kind == "images" and s.contour_stitching not in CONTOUR_STITCHINGS:  # and this (D220)
        raise ValueError(f"Invalid settings: contour_stitching must be one of {CONTOUR_STITCHINGS} (is "
                         f"{s.contour_stitching!r})")
    if kind == "images" and s.pattern == "lines":  # only the contour diagnosis finds them (D153)
        raise ValueError("Lines can only be tried in the contour diagnosis window. Choose horizontal L/S, "
                         "contours or contacts to run.")
    if pins and pins_not_for(kind, s):
        record(f"{len(pins)} pin(s) kept, not applied: {pins_not_for(kind, s)}")
    if kind == "images" and s.pattern == "contours":  # stitched by their contours (D156), compared with the design
        try:
            with computing(gpus=gpus, log=record):  # the stitching's threads and GPUs (D214), ended with the run
                found = stitch_by_contours(folder, records, s, record, lines, progress, pool, store)
        except AnalysisFailed as stopped:  # the calibration's own
            stopped.result.pins = pins
            raise
        if isinstance(found, AnalysisFailed):
            found.result.pins = pins
            raise found
        found.pins = pins
        return found
    horizontal = kind == "images" and s.pattern == HORIZONTAL_LS
    progress(0.0, "Reading the tiles")
    if kind == "images":
        if not records:
            raise ValueError("No images in the folder")
        layer_name = "L/S" if horizontal else "Contact"
        progress(0.0, f"Detecting the {layer_name.lower()} layer")
        layer, datatype = detect_layer(records)
        s = replace(s, layer=layer, datatype=datatype)
        record(f"{layer_name} layer {layer}/{datatype} (the only layer with shapes in the .oas files)")
        image_paths = [str(r.image_path) for r in records]
    if horizontal:
        check_image_records(records, None)  # detect_layer checked the whole folder; a clip can be blank
        record("Horizontal L/S measures the regions between white bands in ten x slices. Both stitchings match heights in "
               "overlaps. X stays at the stage position. Repeating rows need a relative y error smaller than "
               "half the spacing between consecutive centres.")
        if s.realign or s.in_image_correction:
            record("Horizontal L/S uses the paired design clips and moving-window y calibration. "
                   "The two-dimensional realignment and in-image correction are skipped.")
        if s.calibration == RANSAC_AFFINE:  # its calibration is y only (D170): not offered there (D195)
            record("Horizontal L/S is calibrated by the moving window along y: the RANSAC affine is not used")
        if store is not None:
            record("Horizontal L/S does not use the store: every image is extracted again")
        s = horizontal_settings(s)
        tile_ids = [r.tile_id for r in records]
        centers = np.array([(r.center_x_nm, r.center_y_nm) for r in records], dtype=float)
        image_centers = oas_centers = centers
        sizes = np.array([(r.fov_x_nm, r.fov_y_nm) for r in records], dtype=float)
        by_x, neighbours = tile_stripes(centers), tile_neighbours(centers, sizes)
        oas_paths = [str(r.oas_path) if r.oas_path is not None else "" for r in records]
        sem_points, design_points, sem_slopes, design_slopes, sem_cds, design_cds = horizontal_ls.load_centers(
            records, centers, sizes, s, record,
            lambda k, n: progress(LOAD_SHARE * k / n, f"L/S centres of tile {k} of {n}"), pool, detailed_log)
        design_stitch = horizontal_ls.stitch_bands(design_points, design_slopes, centers, sizes, s.design_max_match_nm,
                                                  s, "design")

        def errors(points, sem_corrections, design_corrections):
            return horizontal_ls.paired_rows(points, design_points, sem_slopes, sem_corrections, design_corrections,
                                             centers, sizes, neighbours, s)
    elif kind == "images":
        tile_ids, tiles = load_image_tiles(
            records, s, record, lambda done, total: progress(LOAD_SHARE * done / total, f"Loading tile {done} of {total}"),
            detailed=detailed_log, pool=pool, store=store)
        centers = image_centers = np.array([t.center_nm for t in tiles])
        sizes = np.array([t.fov_nm for t in tiles])
        by_x = tile_stripes(centers)
        sem_points = [t.sem_points_nm() for t in tiles]
        design_points = [t.design_points_nm() for t in tiles]
        design_ok = [t.design.ok for t in tiles]
        neighbours = tile_neighbours(centers, sizes)
        design_stitch = stitch_design(tiles, s.design_max_match_nm, s.outlier_factor, s.min_matched)
        oas_paths = [str(t.oas_path) if t.oas_path is not None else "" for t in tiles]
        oas_centers = np.array([t.center_nm if t.oas_center_nm is None else t.oas_center_nm for t in tiles])

        def nominal_errors(points):  # before the stitching (the in-image map): each tile matched to its own design
            zero = np.zeros((len(points), 2))
            return design_errors(points, design_points, zero, zero, design_ok, s.design_search_nm,
                                 s.design_tolerance_nm, neighbours)

        def errors(points, sem_corrections, design_corrections):  # paired where the stitching put the images (D143)
            return design_errors_after_stitching(points, design_points, sem_corrections, design_corrections,
                                                 design_ok, neighbours, s.design_search_nm, s.design_tolerance_nm,
                                                 s.group_radius_nm)
    else:
        all_tiles = read_contour_folder(folder)
        tiles = [t for t in all_tiles if len(t.design_nm)]
        if not tiles:
            raise ValueError(f"None of the {len(all_tiles)} contour CSV file(s) holds a contact")
        if len(tiles) < len(all_tiles):
            record(f"!! {len(all_tiles) - len(tiles)} file(s) without any contact, left out")
        record(f"{len(tiles)} files, {sum(len(t.design_nm) for t in tiles)} contacts")
        tile_ids = [t.name for t in tiles]
        sem_points = [t.sem_nm for t in tiles]
        design_points = [t.design_nm for t in tiles]
        centers, sizes = tile_boxes_from_points(design_points, s.tile_margin_nm)
        image_centers = np.array([t.center_nm for t in tiles])  # NaN without the DesignX, DesignY columns
        by_x, neighbours = tile_stripes(centers, image_centers), tile_neighbours(centers, sizes)
        design_stitch = stitch_tiles(design_points, centers, sizes, s.design_max_match_nm, s.outlier_factor,
                                     s.min_matched, label="design")
        image_paths, oas_paths, oas_centers = [], [], np.empty((0, 2))

        def errors(points, sem_corrections, design_corrections):  # CSV rows are already paired
            return paired_errors(points, design_points, sem_corrections, design_corrections)

        def nominal_errors(points):
            zero = np.zeros((len(points), 2))
            return errors(points, zero, zero)

    names = [Path(r.image_path).stem for r in records] if kind == "images" else tile_ids
    scan = measured_scan(names, centers, sizes, by_x, s, record, by_x_only=horizontal)
    stripe = scan.stripe
    s = replace(s, first_stripe_upward=scan.first_upward)
    group = np.zeros(0, dtype=np.int64)
    if not horizontal:  # the stripes lying side by side share their moving windows (D192)
        of_stripe, _ = stripe_groups(stripe, scan.direction, neighbours)
        group = of_stripe[stripe]
    offsets = np.zeros((len(tile_ids), 2))  # where each image's SEM stitching starts, from its stage position (D196)
    if pins and not pins_not_for(kind, s):
        offsets = pinned_offsets(pins, [Path(r.image_path).name for r in records], stripe,
                                 measurement_order(names), record)
    intrafield = None
    if s.in_image_correction:  # from the contacts paired at the nominal placement, before the stitching (D53)
        progress(LOAD_SHARE, "In-image distortion map")
        sem_points, intrafield = in_image_corrected(sem_points, nominal_errors(sem_points), image_centers, s, record)
    progress(LOAD_SHARE, "Stitching")
    if horizontal:
        stitch = horizontal_ls.stitch_bands(sem_points, sem_slopes, centers, sizes, s.max_match_nm, s, "SEM")
        slipped = []
        report_stitching(record, "SEM", stitch, tile_ids)
    else:
        stitch, slipped = stitch_pinned(sem_points, centers, sizes, scan.pairs, s, record, tile_ids, offsets)
    report_stitching(record, "Design", design_stitch, tile_ids)

    progress(LOAD_SHARE + 0.1, "Comparing with the design")
    sem_corrections, design_corrections = placement_corrections(stitch.corrections, design_stitch.corrections)["mean"]
    observations = errors(sem_points, sem_corrections, design_corrections)
    if observations.skipped:
        record(f"!! {len(observations.skipped)} tile(s) NOT MEASURED: "
               f"{ {tile_ids[k]: reason for k, reason in observations.skipped.items()} }")
    steps = offset_steps(observations, neighbours, s.design_tolerance_nm) if kind == "images" else []
    if steps:
        record(f"!! The design pairs step by more than design_tolerance_nm between {len(steps)} pair(s) of "
               f"neighbouring images (stitched off each other? one side paired on its own): "
               f"{[(tile_ids[i], tile_ids[j]) for i, j in steps[:10]]}{' ...' if len(steps) > 10 else ''}")
    contacts = merge_observations(observations, design_stitch.corrections, s.group_radius_nm)
    features = "L/S centres" if horizontal else "contacts"
    record(f"{len(observations.tile)} observations -> {len(contacts.count)} {features}")

    # everything but the calibration: what the calibration-only restart starts from (D193)
    found = ReleaseResult(str(folder), kind, s, list(tile_ids), np.asarray(centers), np.asarray(sizes), stripe,
                          sem_points, design_points, stitch, design_stitch, contacts.sem_nm, contacts.design_nm, None,
                          image_paths, lines, oas_paths, oas_centers, slipped=slipped, intrafield=intrafield,
                          stripe_direction=scan.direction, group=group,
                          observations=Observations(observations.tile, observations.sem_nm, observations.design_nm),
                          members=contacts.members, pins=pins)
    if len(contacts.count) < 3:
        unit = "L/S centre(s)" if horizontal else "contact(s)"
        raise AnalysisFailed(f"Only {len(contacts.count)} measured {unit}. The Stitching tab shows the tiles, "
                             f"their SEM images and design, and why each tile was not measured",
                             found, observations.skipped)

    found.moving = calibrated(found, record, observations.skipped,
                              lambda fraction, stage: progress(LOAD_SHARE + 0.15 + 0.05 * fraction, stage))
    if horizontal:  # every band's CD, from the outlines found while loading (D182)
        found.line_space_cd = horizontal_ls.merged_cds(contacts, observations, sem_cds, design_cds)
        bands = found.line_space_cd.band
        record(f"L/S CD of {(bands == horizontal_ls.LINE).sum()} line and {(bands == horizontal_ls.SPACE).sum()} "
               f"space centres (the drawn design bands are the spaces)")
        if (bands == horizontal_ls.NOT_KNOWN).any():
            record(f"!! {(bands == horizontal_ls.NOT_KNOWN).sum()} L/S centre(s) not known as line or space: paired "
                   f"with no design band of their own image, or with bands of both tones")
    progress(1.0, "Done")
    if keep_tiles and kind == "images" and not horizontal:
        found.tiles = LoadedTiles(tiles, observations, contacts)
    return found


def horizontal_settings(s: Settings) -> Settings:
    """The settings a horizontal L/S run uses whatever was asked (D170): the bands as the brightest grey-level class,
    no realignment, no in-image correction, stitched over all overlaps, calibrated by the moving window (y only;
    D195)."""
    return replace(horizontal_ls.band_settings(s), realign=False, in_image_correction=False,
                   stitch_method="all overlaps", calibration="moving window")


def calibrated(r: ReleaseResult, log, not_measured: dict | None = None,
               progress: Callable[[float, str], None] = lambda fraction, stage: None) -> MovingWindowResult:
    """THE calibration of a run whose contacts are merged (D193): analyse_folder and the calibration-only restart
    (recalibrated) both call it. From the merged contacts (r.sem_nm, r.design_nm, r.members), the observations
    (r.observations), the stripes and r.settings; r.moving is not read. The moving-window affine along the direction
    of travel (fitted_moving_window, D192), or with settings.calibration RANSAC affine one affine for the whole run
    (ransac_calibration, D195); horizontal L/S as before D192 (D170): along y over the stripes by x, a y-only fit, a
    window of fewer than 3 centres stops the run. AnalysisFailed (r, and not_measured: why each tile was not measured)
    if no contact gets a correction. progress(fraction, stage): how far the calibration is, 0..1."""
    s, o = r.settings, r.observations
    window, step = s.moving_window_um * 1000, s.moving_step_um * 1000
    if s.calibration == RANSAC_AFFINE and not r.horizontal_ls:
        if s.moving_window_per_stripe:  # a user who ticked it could take the RANSAC affine for one per stripe
            log("The RANSAC affine is one for the whole run: moving_window_per_stripe does not apply to it")
        try:
            return ransac_calibration(r.sem_nm, r.design_nm, log, progress, across=r.across)
        except ValueError as error:  # every sample degenerate: the contacts on one line
            raise AnalysisFailed(f"{error}, so no contact could be corrected. The Stitching tab shows the tiles, their "
                                 f"SEM images and design", r, not_measured or {}) from None
    progress(0.0, "Moving-window affine")
    if r.horizontal_ls:
        # Ignore sub-slice x scatter and heights indistinguishable within the design matching tolerance.
        span = (r.sizes[:, 0].min() / (2 * horizontal_ls.SLICES), s.design_tolerance_nm)
        if not s.moving_window_per_stripe:
            return moving_window_affine(r.sem_nm, r.design_nm, window, step, y_only=True, min_span_nm=span)
        # every image by its own stripe's windows, on the observations (D123)
        moving = moving_window_per_stripe(o.sem_nm, o.design_nm, r.stripe[o.tile], r.members, window, step,
                                          y_only=True, min_span_nm=span)
        log(f"Moving-window affine per stripe: {len(moving.centres_nm)} windows in {len(set(moving.stripe))} "
            f"stripe(s)")
        return moving
    of_stripe = np.zeros(len(r.stripe_direction), dtype=np.int64)  # the group of each stripe
    of_stripe[r.stripe] = r.group
    moving = fitted_moving_window(o, r, r.stripe, r.stripe_direction, r.group,
                                  group_directions(of_stripe, r.stripe, r.stripe_direction), s, log)
    if not corrected(moving).any():
        raise AnalysisFailed("No moving window holds 3 contacts, so no contact could be corrected. The Stitching "
                             "tab shows the tiles, their SEM images and design", r, not_measured or {})
    return moving


def calibration_only(shown: ReleaseResult, s: Settings) -> bool:
    """Whether running the folder of the run shown with the parameters s needs only its calibration redone (D193):
    the run is complete (not a failed one), of this ANALYSIS, and keeps what its calibration takes (r.observations;
    runs saved before do not); and of the parameters of its kind of folder (PARAMETERS) only calibration ones
    (CALIBRATION) differ. What the run sets itself (the contact layer, the scan's direction; horizontal L/S its own
    settings, horizontal_settings) does not count."""
    if shown.moving is None or shown.analysis != ANALYSIS or shown.observations is None:
        return False
    asked = horizontal_settings(s) if shown.horizontal_ls else s
    changed = {name for name in PARAMETERS[shown.kind] if getattr(asked, name) != getattr(shown.settings, name)}
    return bool(changed) and changed <= set(CALIBRATION)


def recalibrated(shown: ReleaseResult, settings: Settings, log: Callable[[str], None] = print,
                 progress: Callable[[float, str], None] = lambda fraction, stage: None) -> ReleaseResult:
    """The run shown with only its calibration redone, with the calibration parameters (CALIBRATION) of `settings`
    (D193; for when they are all that changed, calibration_only): calibrated on its own merged contacts and
    observations, nothing read, extracted or stitched again. Everything else is the run's (stitchings, contacts,
    areas, contact sizes, L/S CDs, tiles kept). Its log: the run's, a line saying what was reused and what changed,
    then what the calibration logged."""
    asked = horizontal_settings(settings) if shown.horizontal_ls else settings  # as calibration_only compares them
    s = replace(shown.settings, **{name: getattr(asked, name) for name in CALIBRATION})
    lines = list(shown.log)

    def record(text: str):
        lines.append(text)
        log(text)
    changes = ", ".join(f"{name} {getattr(shown.settings, name)} → {getattr(s, name)}" for name in CALIBRATION
                        if getattr(s, name) != getattr(shown.settings, name))
    reused = "the extraction" if shown.kind == "images" else "the contacts read from the files"
    record(f"Reused: {reused} and the stitching. Redone: the calibration ({changes})")
    new = replace(shown, settings=s, moving=None, log=lines, version=__version__, analysis=ANALYSIS)
    new.moving = calibrated(new, record, progress=progress)
    progress(1.0, "Done")
    return new


def only_contacts(r: ReleaseResult, rows: np.ndarray) -> ReleaseResult:
    """The run with only these contacts (rows of r.design_nm) and the observations they merge: what `calibrated` takes
    to calibrate them on their own (D228). Its tiles, stripes and stitchings stay the run's."""
    o = r.observations
    kept = np.unique(np.concatenate([r.members[k] for k in rows]))
    at = np.full(len(o.tile), -1)
    at[kept] = np.arange(len(kept))
    observations = Observations(o.tile[kept], o.sem_nm[kept], o.design_nm[kept],
                                o.across[kept] if len(o.across) else o.across)
    return replace(r, sem_nm=r.sem_nm[rows], design_nm=r.design_nm[rows], observations=observations,
                   members=[at[r.members[k]] for k in rows], across=r.across[rows] if len(r.across) else r.across,
                   moving=None)


def calibrated_area(r: ReleaseResult, area: Area, log=lambda text: None,
                    progress: Callable[[float, str], None] = lambda fraction, stage: None) -> MovingWindowResult:
    """The run's calibration (settings.calibration: the moving window or the RANSAC affine) fitted on the contacts of
    one area alone (by design position, D228), as if only they had been measured: the windows run from the area's
    first contact to its last, the RANSAC affine is the area's own. One row per contact of the run, those outside the
    area without an error (NaN). Nothing is stitched again and r is not changed. ValueError, in words, if no affine
    can be fitted on them."""
    rows = np.flatnonzero(area.contains(r.design_nm))
    if len(rows) < 3:
        raise ValueError(f"it holds {len(rows)} {'L/S centres' if r.horizontal_ls else 'contacts'}, an affine needs 3")
    try:
        found = calibrated(only_contacts(r, rows), log, progress=progress)
    except AnalysisFailed:  # its message is about a whole run
        raise ValueError("no affine can be fitted on its contacts (too few in every window, or all on one "
                         "line)") from None

    def of_the_run(values: np.ndarray, missing) -> np.ndarray:  # per contact of the area -> per contact of the run
        every = np.full((len(r.design_nm), *values.shape[1:]), missing, dtype=values.dtype)
        every[rows] = values
        return every
    across_nm = found.across_nm
    if len(r.across):  # pattern contours (D217): given in every area, one without a contact measured one way too
        across_nm = of_the_run(across_nm if len(across_nm) else np.full(len(rows), np.nan), np.nan)
    return replace(found, residuals=of_the_run(found.residuals, np.nan), window=of_the_run(found.window, -1),
                   inliers=of_the_run(found.inliers, False) if len(found.inliers) else found.inliers,
                   across_nm=across_nm)


def calibrated_areas(r: ReleaseResult, areas: list[Area], log=lambda text: None,
                     progress: Callable[[float, str], None] = lambda fraction, stage: None
                     ) -> list[MovingWindowResult | str]:
    """Each area calibrated on its own (calibrated_area), or in words why it could not be; logged."""
    found = []
    for k, area in enumerate(areas):
        report = lambda fraction, stage, k=k, area=area: progress((k + fraction) / len(areas), f"{area.name}: {stage}")
        report(0.0, "calibrating its contacts")  # Cancel is seen here too, between two areas
        log(f"Area {area.name}: {int(area.contains(r.design_nm).sum())} contacts, calibrated on their own")
        try:
            found.append(calibrated_area(r, area, log, report))
        except ValueError as error:
            log(f"!! Area {area.name} not calibrated: {error}")
            found.append(str(error))
    return found


def mean_errors(fits: list[MovingWindowResult]) -> MovingWindowResult:
    """The errors of areas each calibrated on its own, together: a contact in two of them gets the mean of its errors
    in both, as one seen by two groups of stripes (D192). One area: its own result. Several: the windows of each in
    turn, a contact's window that of its first area, an inlier one of any of them."""
    if len(fits) == 1:
        return fits[0]
    n = len(fits[0].residuals)
    contact = np.tile(np.arange(n), len(fits))

    def mean(parts: list[np.ndarray]) -> np.ndarray:
        return mean_per_contact(np.concatenate(parts), contact, n)
    window, first = np.full(n, -1), np.cumsum([0] + [len(m.centres_nm) for m in fits])
    for m, start in reversed(list(zip(fits, first))):
        window = np.where(m.window >= 0, m.window + start, window)
    joined = {name: np.concatenate([getattr(m, name) for m in fits])
              for name in ("centres_nm", "models", "references", "counts", "stripe", "direction", "group", "skipped")}
    return MovingWindowResult(
        np.column_stack([mean([m.residuals[:, c] for m in fits]) for c in (0, 1)]), window, **joined,
        inliers=np.any([m.inliers for m in fits], axis=0) if len(fits[0].inliers) else fits[0].inliers,
        across_nm=mean([m.across_nm for m in fits]) if len(fits[0].across_nm) else fits[0].across_nm)


def _edge_tile(image_path, fov_nm, options: dict, log: StepLog | None = None,
               design: tuple | None = None) -> tuple[EdgePoints, int, int, float]:
    """One SEM image's contours of any pattern (pipeline.find_contours, refined) as edge points in tile-local nm, how
    many of them are closed and open, and the pixel size in nm; at module level so that worker processes can run
    it. design: (its .oas, (layer, datatype), design_search_nm) to keep only the inner side of every band (D199);
    what that did goes into log.counts (side_counts)."""
    with timed(log, "read image"):
        image = load_sem_image(image_path)
    pixel_nm = fov_nm[0] / image.shape[1]
    refined = find_contours(image, **options, log=log, **design_options(design, image.shape, pixel_nm, log))[1]
    if refined.side is not None and log is not None:
        log.counts.update(side_counts(refined.side))
    points = edge_points(refined, image.shape, pixel_nm)
    return points, int(refined.closed.sum()), int((~refined.closed).sum()), pixel_nm


def design_options(design: tuple | None, image_shape: tuple[int, int], pixel_nm: float,
                   log: StepLog | None = None) -> dict:
    """find_contours' design_shapes and design_search_px for design = (.oas, layer, search in nm), or none (no design
    asked for, or no clip: both sides kept, counted in log.counts["design side: no clip"])."""
    if design is None:
        return {}
    oas_path, layer, search_nm = design
    with timed(log, "read the design clip"):
        shapes = design_shapes_px(oas_path, layer, image_shape, pixel_nm)
    if shapes is None:
        if log is not None:
            log.counts["design side: no clip"] = 1
        return {}
    return {"design_shapes": shapes, "design_search_px": search_nm / pixel_nm}


def side_counts(side) -> dict:
    """What the inner side from the design did in one image (features.design_side.DesignSide), as log counts."""
    return {"design side: kept": side.kept, "design side: dropped": side.dropped, "design side: unsure": side.unsure,
            "design side: reversed": int(side.reversed), "design side: on band": float(side.on_band)}


def _timed_edge_tile(image_path, fov_nm, options: dict, entry=None, design: tuple | None = None):
    """Carry each worker's extraction step log back to the run, including configured denoising/upscaling. entry: the
    image's place in the store (release.store.Entry, D193), where its result is stored as soon as it is done; last,
    why that failed ("" if it did not, or without an entry). design: as _edge_tile."""
    timing = StepLog()
    found = _edge_tile(image_path, fov_nm, options, log=timing, design=design), timing.seconds, timing.counts
    return (*found, "" if entry is None else entry.write_edges(found))


def stitch_by_contours(folder, records: list, s: Settings, record, lines: list[str], progress,
                       pool: ProcessPoolExecutor | None = None, store=None) -> ReleaseResult | AnalysisFailed:
    """The run of an image folder with pattern contours (D156): every image's contours of any pattern (worker
    processes, as the tiles of a contact run), the images placed by them (placed_images; the placement's fingerprint
    logged) and how far the edges of every overlap then lie apart (overlap_distances), then each image's design placed
    on its contours and every pattern measured (placed_on_design, D207, D215, D216), the patterns measured both ways
    calibrated as a contact run's contacts are (contour_units.unit_observations, calibrated), logged with record
    (lines: the log so far). Returns the calibrated result, or the AnalysisFailed to raise: without
    a design clip stitched_only (its result, the stitching alone, shows on the Stitching tab and is not saved); with
    fewer than 3 patterns measured, a failed run. store (release.store.Store, D193): the images stored with the key of
    what their worker would be sent are read from it; the others are extracted and stored as each is done."""
    if not records:
        raise ValueError("No images in the folder")
    n, tile_ids = len(records), [r.tile_id for r in records]
    centers = np.array([[r.center_x_nm, r.center_y_nm] for r in records], dtype=float)
    sizes = np.array([[r.fov_x_nm, r.fov_y_nm] for r in records], dtype=float)
    record("Pattern contours: the images are stitched by their contours, each image's design placed on them and every "
           "pattern measured against it; the patterns measured both ways are calibrated as contacts are")
    scan = measured_scan([Path(r.image_path).stem for r in records], centers, sizes, tile_stripes(centers), s, record)
    if s.detection == CANNY:
        record(f"Detection canny: no threshold; each line of Canny's edge pixels (at least {s.min_length_px} px) a "
               f"contour at the gradient's peak, facing the brighter side; a bright band gives two")
    if uses_inner_contours(s):
        record("Inner contours only: a region with another region inside it is the background and gives no contour; "
               "every other region gives its outer boundary")
    if uses_edge_noise(s):
        record(f"Noisy edges: a region whose refined edge points scatter across the edge by more than "
               f"{s.max_edge_noise_px:g} px (robust sigma) is left out, all its contours")
    if uses_edges_before_denoise(s):
        record(f"Edges before the denoising: the regions are found in the denoised image ({s.denoise}), their edges "
               f"refined on the image before it")
    if uses_smoothing(s):
        record(f"Smoothed contours: each refined point put on a cubic fitted to the "
               f"{max(s.smooth_window * s.upscale, 5) | 1} points around it along its contour (Savitzky-Golay)")
    side = uses_design_side(s)
    if s.inner_from_design and not side:
        record(f"Inner side from the design: not used, it needs detection band (detection is {s.detection})")
    if side:
        layer, datatype = detect_layer(records)
        s = replace(s, layer=layer, datatype=datatype)
        record(f"Inner side from the design: only the inside of every pattern is kept, the side of each white band "
               f"its .oas clip says (layer {layer}/{datatype}, the only layer with shapes; each clip placed up to "
               f"{s.design_search_nm:g} nm from its image)")
    clips = [str(r.oas_path) if side and r.oas_path is not None else "" for r in records]
    designs = [(clip, (s.layer, s.datatype), s.design_search_nm) if side else None for clip in clips]
    extraction_started, extraction_work, tv_rounds = time.perf_counter(), StepLog(), []
    options = any_shape_options(s)
    # each image's file in the store, keyed by what its worker is sent: the files it reads and the values besides them
    entries = [None if store is None else
               store.entry("contours", [r.image_path] + ([clip] if clip else []),
                           (tuple(size), options) + ((design[1:],) if side else ()))
               for r, size, clip, design in zip(records, sizes, clips, designs)]
    found, unreadable, unwritten = {}, [], []  # image -> its extraction as _timed_edge_tile gives it
    for k, entry in enumerate(entries):  # the stored images first
        stored, problem = (None, "") if entry is None else entry.edges()
        unreadable += [problem] if problem else []
        if stored is not None:
            found[k] = stored
            progress(LOAD_SHARE * len(found) / n, f"Contours of image {k + 1} of {n} read from the store")
    read = len(found)
    todo = [k for k in range(n) if k not in found]
    workers = contour_workers([records[k].image_path for k in todo], s.upscale, record, pool=pool) if todo else 1
    # the entries are looked up as each image is sent: after a write that failed, none is stored
    arguments = ((str(records[k].image_path), tuple(sizes[k]), options, None if unwritten else entries[k], designs[k])
                 for k in todo)
    with helper_pool(workers) if pool is None else nullcontext(pool) as helpers:  # a pool given is left running
        with closing(bounded_results(helpers, _timed_edge_tile, arguments, workers)) as results:
            for k, (extraction, seconds, counts, problem) in zip(todo, results):
                if problem and not unwritten:
                    record(f"!! The store could not be written ({problem}): the run goes on without storing")
                unwritten += [problem] if problem else []
                for name, elapsed in seconds.items():
                    extraction_work.add(name, elapsed)
                if "total variation rounds" in counts:
                    tv_rounds.append(counts["total variation rounds"])
                found[k] = extraction, seconds, counts
                progress(LOAD_SHARE * len(found) / n, f"Contours of image {k + 1} of {n}")
    edges, pixels, closed, opened, counted = [], [], 0, 0, []
    for k in range(n):
        (points, n_closed, n_open, pixel), _, counts = found.pop(k)
        points.xy += centers[k]  # this result is owned here; do not keep a second coordinate array
        edges.append(points)
        pixels.append(pixel)
        closed, opened = closed + n_closed, opened + n_open
        counted.append(counts)
    if store is not None:
        record(f"Images: {read} read from the store, {n - read} extracted"
               + ("" if store.read else " (Restart from the images: the store was not read)"))
    if unreadable:
        record(f"!! {len(unreadable)} stored image(s) could not be read, so they were extracted again: "
               f"{unreadable[:10]}{' ...' if len(unreadable) > 10 else ''}")
    record(f"{n} images: {closed} closed and {opened} open contours, {sum(len(e.xy) for e in edges)} edge points")
    for line in design_side_text(counted, tile_ids, s.design_search_nm) if side else []:
        record(line)
    if uses_edge_noise(s):
        noisy = [c.get("noisy edge", 0) for c in counted]
        record(f"Noisy edges: {sum(noisy)} region(s) left out, in {sum(1 for m in noisy if m)} of {n} images")
        emptied = [tile_ids[k] for k, e in enumerate(edges) if len(e.xy) == 0 and noisy[k]]
        if emptied:
            record(f"!! {len(emptied)} image(s) left without a contour by the noisy-edge limit: {emptied}")
    record(f"Contour edge arrays retained: {sum(e.xy.nbytes + e.normals.nbytes for e in edges) / 2 ** 30:.3f} GiB")
    stages = {"contour extraction": time.perf_counter() - extraction_started}  # each stage's seconds, for the last line
    record(f"Contour extraction: {stages['contour extraction']:.3f} s elapsed; "
           f"denoise={s.denoise}, upscale={s.upscale}")
    for name, elapsed in extraction_work.seconds.items():
        record(f"Contour extraction work: {name}: {elapsed:.3f} s summed across workers (not run elapsed time)")
    if tv_rounds:
        record(f"Contour extraction TV rounds: median {np.median(tv_rounds):g}, maximum {max(tv_rounds)}")
    empty = [tile_ids[k] for k, e in enumerate(edges) if len(e.xy) == 0]
    if empty:
        record(f"!! {len(empty)} image(s) without a contour: {empty}")

    progress(LOAD_SHARE, "Stitching by contours")
    record(current().text())
    start = time.perf_counter()
    timing = StepLog()
    pixel_nm = float(np.median(pixels))
    corrections = placed_images(edges, centers, sizes, tile_ids, s, pixel_nm, record, timing,
                                lambda fraction, stage: progress(LOAD_SHARE + (DESIGN_SHARE - LOAD_SHARE) * fraction,
                                                                 stage))
    record(f"Placement fingerprint: {placement_fingerprint(corrections)}")
    with timed(timing, "check overlaps after placement"):
        distances = overlap_distances(edges, centers, sizes, corrections, pixel_nm)
    record(overlap_distance_text(distances, tile_ids))
    for name, seconds in timing.seconds.items():
        record(f"Contour stitching time: {name}: {seconds:.3f} s")
    record("Contour stitching time: the steps done at the same time add up their threads' seconds (more than the time "
           "that passed)")
    record("Contour stitching work: " + ", ".join(f"{name}={value}" for name, value in timing.counts.items()))
    longest = max(timing.seconds, key=timing.seconds.get)
    record(f"Contour stitching slowest step: {longest} ({timing.seconds[longest]:.3f} s)")
    stages["stitching"] = time.perf_counter() - start

    progress(DESIGN_SHARE, "Placing the design on the contours")
    start = time.perf_counter()
    on_design = placed_on_design(records, s, edges, centers, sizes, corrections, pixel_nm, record,
                                 lambda fraction, stage: progress(DESIGN_SHARE + (CALIBRATION_SHARE - DESIGN_SHARE)
                                                                  * fraction, stage), pool)
    stages["design comparison"] = time.perf_counter() - start
    image_paths, none = [str(r.image_path) for r in records], [np.empty((0, 2)) for _ in range(n)]
    if on_design is None:  # nothing to compare with: the stitching alone (D156)
        result = ReleaseResult(str(folder), "images", s, tile_ids, centers, sizes, scan.stripe, none, list(none),
                               StitchResult([], [], corrections), StitchResult([], [], np.zeros((n, 2))),
                               np.empty((0, 2)), np.empty((0, 2)), None, image_paths, lines,
                               stripe_direction=scan.direction, contour_clips=clips if side else [])
        progress(1.0, "Done")
        return AnalysisFailed("The images are stitched by their contours (Stitching tab); they are not compared with "
                              "the design (the log says why).", result, {}, stitched_only=True)

    s, design_corrections, placement, fits = on_design
    progress(CALIBRATION_SHARE, "Taking the patterns measured as the calibration's points")
    points = unit_observations(fits, corrections, design_corrections, placement.skipped)
    one = int(np.isfinite(points.unit_across[:, 0]).sum())
    record(f"{len(points.sem_nm) - one} patterns measured both ways and {one} across only: the calibration's points")
    of_stripe, _ = stripe_groups(scan.stripe, scan.direction, tile_neighbours(centers, sizes))
    s = replace(s, first_stripe_upward=scan.first_upward)
    oas_paths = [str(r.oas_path) if r.oas_path is not None else "" for r in records]
    o = points.observations
    found = ReleaseResult(str(folder), "images", s, tile_ids, centers, sizes, scan.stripe, points.sem_points,
                          points.design_points, StitchResult([], [], corrections),
                          StitchResult([], [], design_corrections), points.sem_nm, points.design_nm, None, image_paths,
                          lines, oas_paths, centers, stripe_direction=scan.direction, group=of_stripe[scan.stripe],
                          observations=Observations(o.tile, o.sem_nm, o.design_nm, points.across),
                          members=points.members, contour_clips=clips if side else [],
                          design_offsets=placement.offsets, across=points.unit_across)
    if len(points.sem_nm) < 3:
        return AnalysisFailed(f"Only {len(points.sem_nm)} pattern(s) measured against the design. The "
                              f"Stitching tab shows the images, their contours and design, and why each image was "
                              f"not placed", found, placement.skipped)
    start = time.perf_counter()
    found.moving = calibrated(found, record, placement.skipped,
                              lambda fraction, stage: progress(CALIBRATION_SHARE + (1 - CALIBRATION_SHARE) * fraction,
                                                               stage))
    stages["calibration"] = time.perf_counter() - start
    slowest = max(stages, key=stages.get)
    record("Pattern contours run time: " + ", ".join(f"{name} {seconds:.1f} s" for name, seconds in stages.items())
           + f"; slowest: {slowest}")
    progress(1.0, "Done")
    return found


def placed_images(edges: list[EdgePoints], centers: np.ndarray, sizes: np.ndarray, tile_ids: list[str], s: Settings,
                  pixel_nm: float, record, timing: StepLog, progress) -> np.ndarray:
    """The images placed by their contours the way s.contour_stitching says (D220): all at once
    (contour_islands.placed_all_at_once), or one image after the other (contour_stitching.placed_by_contours, on the
    pixel grid, or coarse to fine with coarse_search_px > 1, D213); up to max_match_nm from their stage positions.
    edges: per image its edge points, mask nm at its stage position. Logs how they were placed; returns their
    corrections ((n, 2) nm; NaN: not placed)."""
    start, coarse = time.perf_counter(), s.coarse_search_px > 1
    if s.contour_stitching == ALL_AT_ONCE:
        found = placed_all_at_once(
            edges, centers, sizes, s.max_match_nm, pixel_nm,
            lambda done, total: progress(done / total, f"Stitching overlap {done} of {total} by its contours"),
            log=timing)
        corrections, choices, unsure = found.corrections, found.choices, all_at_once_text(found, tile_ids)
    else:
        corrections, choices = placed_by_contours(
            edges, centers, sizes, s.max_match_nm, pixel_nm,
            lambda placed, total: progress(placed / total, f"Placing image {placed} of {total} by its contours"),
            log=timing, coarse_px=s.coarse_search_px)
        unsure = tied_text(choices, tile_ids)
    record(contour_stitching_text(s, choices, corrections, len(tile_ids), time.perf_counter() - start))
    for line in unsure + not_placed_text(corrections, tile_ids):
        record(line)
    if coarse and s.contour_stitching == ALL_AT_ONCE:
        record(f"coarse_search_px {s.coarse_search_px} not used: it is for the stitching one image after the other")
    elif coarse:
        record(f"Stitching by contours searched the ±{s.max_match_nm:g} nm window on a {s.coarse_search_px}-pixel "
               f"grid first, then pixel by pixel near the best positions: {timing.counts['fine_shifts']} shifts "
               f"compared on the pixel grid (each against one placed neighbour), "
               f"{timing.counts['full_window_searches']} searches over the full window (a pattern repeating within "
               f"it)")
    return corrections


def placed_on_design(records: list, s: Settings, edges: list[EdgePoints], centers: np.ndarray, sizes: np.ndarray,
                     corrections: np.ndarray, pixel_nm: float, record, progress,
                     pool: ProcessPoolExecutor | None = None
                     ) -> tuple[Settings, np.ndarray, DesignPlacement, UnitFits] | None:
    """Pattern contours (D207): each image's design placed on its stitched contours. Every image's .oas clip read as
    edge points (read_clips, D226: each opened once, by the worker processes of pool where they take long; the layer
    the one with shapes over all clips, as contact runs find it, only_layer); which way the
    clips draw told on the image with the most edge points (clip_tone), every clip then taken to draw that way; the
    clips stitched by their outlines (stitched_clips) and their outlines joined across the clips
    (contour_units.joined_outlines, within group_radius_nm, D215); every image's offset SEM − design where the two
    stitchings put them (design_offsets: up to design_search_nm on its own, edges within design_tolerance_nm; all images
    at once if the run computes on a GPU, else one after the other, D223); the units cut from the design (design_units,
    piece_nm, D216) and each measured once from every image that sees it (measured_units; corners left out on request,
    corner_margin_nm), all logged with record. edges: per image its edge points, mask nm at its stage position. Returns
    (s with the layer, the design corrections, the placement, the units measured), or None, logged with !!, without a
    clip or a single layer to read."""
    n, tile_ids = len(records), [r.tile_id for r in records]
    if not any(r.oas_path is not None and Path(r.oas_path).is_file() for r in records):
        record("!! Not compared with the design: no image has an .oas clip")
        return None
    machine, memory_before, timing = MachineLoad(), memory_gb(), StepLog()
    with timed(timing, "read the clips"):
        clips, reading = read_clips(records, sizes, pixel_nm, progress, pool)
    try:
        layer = only_layer(reading.layers)
    except ValueError as error:
        record(f"!! Not compared with the design: {error}")
        return None
    s = replace(s, layer=layer[0], datatype=layer[1])
    record(f"Design clips: {sum(c is not None for c in clips)} of {n} images have one (layer {layer[0]}/{layer[1]}, "
           f"the only layer with shapes); their outlines give {sum(len(c.points.xy) for c in clips if c)} edge "
           f"points, those along the clips' frames left out")
    for line in clip_reading_text(reading, tile_ids, sizes, machine, memory_before):
        record(line)

    def took(step, work: StepLog | None = None):  # each step's time as soon as it is done, so that a run stopped
        detail = ""                                   # later still says it; with work, where it went
        if work is not None and work.seconds:
            detail = (" (" + ", ".join(f"{name} {seconds:.1f} s" for name, seconds in work.seconds.items()) + "; "
                      + ", ".join(f"{name}={value}" for name, value in work.counts.items()) + ")")
        record(f"Design comparison time: {step}: {timing.seconds[step]:.1f} s{detail}")

    took("read the clips")

    with_clip = [k for k in range(n) if clips[k] is not None and not np.isnan(corrections[k]).any()]
    known = {}
    if with_clip:  # which way the clips draw, told on the image with the most edge points
        k = max(with_clip, key=lambda t: len(edges[t].xy))
        progress(0.25, "Telling which way the design clips draw")
        tone_work = StepLog()
        with timed(timing, "tell which way the clips draw"):
            tone, fit = clip_tone(clips[k], edges[k].moved(-centers[k]), sizes[k], s.design_search_nm, pixel_nm,
                                  s.design_tolerance_nm, tone_work)
        record(tone_text(tone, fit, tile_ids[k]))
        took("tell which way the clips draw", tone_work)
        if tone == -1:
            clips = [None if c is None else c.reversed() for c in clips]
        if fit is not None:
            known[k] = fit

    progress(0.3, "Stitching the design clips")
    clip_work = StepLog()
    with timed(timing, "stitch the clips"):
        design_corrections = stitched_clips(clips, centers, sizes, tile_ids, s, pixel_nm, record, clip_work,
                                            lambda fraction, stage: progress(0.3 + 0.5 * fraction, stage))
    took("stitch the clips", clip_work)

    progress(0.8, "Joining the design outlines across the clips")
    neighbours = tile_neighbours(centers, sizes)
    with timed(timing, "join the outlines across the clips"):
        placed = placed_clips(clips, design_corrections, centers, sizes)
        joined = joined_outlines(placed, neighbours, s.group_radius_nm, FRAME_PX * pixel_nm)
    for line in joined_text(joined, s.group_radius_nm):
        record(line)
    took("join the outlines across the clips")

    progress(0.8, "Placing every image's design on its contours")
    placement_work, at_once = StepLog(), bool(current().devices)
    record("The design is placed on the contours " + (
        "all images at once, their edges paired on the GPU" if at_once else
        "one image after the other (all at once with a GPU chosen under Analysis > Contour stitching on)"))
    with timed(timing, "place every image's design"):
        placement = design_offsets(edges, clips, corrections, design_corrections, centers, sizes, neighbours,
                                   s.design_search_nm, s.design_tolerance_nm, pixel_nm, known,
                                   lambda done, total: progress(0.8 + 0.1 * done / total,
                                                                f"Placing the design of image {done + 1} of {total}"),
                                   placement_work, placed, at_once)
    for line in design_placement_text(placement, tile_ids, neighbours, s):
        record(line)
    took("place every image's design", placement_work)

    progress(0.9, "Cutting the design into the units measured")
    image_nm = sizes.min(axis=0)
    piece_nm = s.piece_nm or float(image_nm.min()) / 10
    with timed(timing, "cut the outlines into units"):
        units = design_units(joined, image_nm, piece_nm)
    record(units_text(units))
    took("cut the outlines into units")

    progress(0.92, "Measuring every pattern against its design")
    with timed(timing, "measure the units"):
        fits = measured_units(edges, joined, units, corrections, placement.offsets, neighbours, s.design_tolerance_nm,
                              FRAME_PX * pixel_nm, s.corner_margin_nm,
                              lambda done, total: progress(0.92 + 0.08 * done / total,
                                                           f"Measuring the patterns of image {done + 1} of {total}"),
                              placement.partners)
    for line in unit_text(fits, tile_ids, s):
        record(line)
    took("measure the units")
    return s, design_corrections, placement, fits


CLIP_STEPS = ("open the file", "find the layer", "merge the shapes", "take their corners", "make the edge points")
# The design clips are read on this thread alone for this long; worker processes are asked for only if the clips
# then left would take it longer than this again, so a folder of light clips starts none.
ALONE_S = 2.0
# What stops the worker processes' reading of the clips, not the run: one ended, they could not be started, or one
# had too little memory.
WORKERS_FAIL = (BrokenProcessPool, OSError, MemoryError)


@dataclass
class ClipReading:
    """What reading the design clips gave besides the clips (read_clips): the layers they hold, and where the time
    went, for the log."""
    work: StepLog              # every step's seconds (CLIP_STEPS) and the counts, over all clips
    logs: list                 # per image its clip's (steps' seconds, counts); None: no clip
    seconds: np.ndarray        # (n,) per image its clip's seconds; NaN: no clip
    layers: dict = field(default_factory=dict)  # (layer, datatype) -> the first file with shapes on it
    extent_nm: float = 0.0     # the largest width or height of one clip's drawn shapes
    file_bytes: int = 0
    alone: int = 0             # the clips read on this thread; the others were read by the worker processes
    workers: int = 0           # the worker processes asked for (clip_workers); 1: only one allowed, so none asked
                               # for; 0: the clips were not worth any
    ready_s: float = np.nan    # how long after that the first was ready; NaN: none before the last clip was read
    stopped: str = ""          # why the workers stopped before they had read their clips, which this thread then read


def _read_clip(oas_path: str, fov_nm, pixel_nm: float) -> tuple:
    """One image's .oas clip, opened once; at module level so that worker processes can run it. Returns the layers
    that hold shapes in it; its edge points (contour_design.design_edges of io.design.drawn_shapes) if that is one
    layer, none (an empty DesignEdges) for a clip without a shape, and None for a clip with several layers, which is
    not read (the run cannot tell which one is the design: placed_on_design); each step's seconds and the counts (a
    StepLog's, which itself cannot be sent from a worker); the largest width or height of its drawn shapes, nm."""
    log = StepLog()
    with timed(log, "open the file"):
        layout = load_layout(oas_path)
    with timed(log, "find the layer"):
        layers = layers_with_shapes(layout)
    if len(layers) > 1:
        return layers, None, log.seconds, log.counts, 0.0
    shapes = drawn_shapes(layout, *layers[0], log=log) if layers else []
    with timed(log, "make the edge points"):
        clip = design_edges(shapes, fov_nm, pixel_nm, log)
    rings = [ring for rings in shapes for ring in rings]
    extent = float(np.ptp(np.concatenate(rings), axis=0).max()) if rings else 0.0
    return layers, clip, log.seconds, log.counts, extent


def _ready() -> bool:
    """Asked of the worker processes before they are given design clips (read_clips): an answer says that one of
    them has started and has loaded this module."""
    return True


def read_clips(records: list, sizes: np.ndarray, pixel_nm: float, progress,
               pool: ProcessPoolExecutor | None = None) -> tuple[list, ClipReading]:
    """Every image's .oas clip as edge points (_read_clip; None: no clip), progress(fraction of the design
    comparison, stage) after each; and the layers the clips hold and where the time went, clip by clip and step by
    step (ClipReading).

    The clips are read one after the other on this thread for ALONE_S seconds. If those left would then take it
    longer than that again, worker processes are asked for (clip_workers of them: those of pool, which is left
    running, else of a pool started here and ended with the reading). This thread reads on until the first of them
    is ready; they read the rest, several clips at a time (D226). If they cannot be started, or one of them ends or
    has too little memory, this thread reads the clips left (ClipReading.stopped says why). Threads would not do:
    KLayout keeps Python's lock while it works."""
    n = len(records)
    clips, layers = [None] * n, [()] * n
    reading = ClipReading(StepLog(), [None] * n, np.full(n, np.nan))
    todo = deque(k for k, r in enumerate(records) if r.oas_path is not None and Path(r.oas_path).is_file())
    without, started = n - len(todo), time.perf_counter()

    def arguments(k: int) -> tuple:  # what _read_clip is given for image k
        return str(records[k].oas_path), sizes[k], pixel_nm

    def take(k: int, found: tuple):
        layers[k], clips[k], seconds, counts, extent = found
        reading.logs[k], reading.seconds[k] = (seconds, counts), sum(seconds.values())
        reading.extent_nm = max(reading.extent_nm, extent)
        reading.file_bytes += Path(records[k].oas_path).stat().st_size
        for name, value in seconds.items():
            reading.work.add(name, value)
        for name, value in counts.items():
            reading.work.count(name, value)
        done = without + int(np.isfinite(reading.seconds).sum())
        progress(0.2 * done / n, f"Reading the design clip of image {done} of {n}")

    def read_here(enough):
        """Clips read on this thread, one after the other, until none is left or enough() says so."""
        while todo and not enough():
            k = todo.popleft()
            take(k, _read_clip(*arguments(k)))
            reading.alone += 1

    def worth_workers() -> bool:  # at this thread's pace so far, the clips left take it longer than ALONE_S again
        passed = time.perf_counter() - started
        return passed > ALONE_S and passed * len(todo) > ALONE_S * reading.alone

    def workers_stopped(error: Exception):
        """The workers cannot start or go on: this thread reads the clips left. Kept workers of which one has ended
        fail the run instead, as in every other step: MaskReg then starts new ones (D151)."""
        if pool is not None and isinstance(error, BrokenProcessPool):
            raise error
        reading.stopped = f"{type(error).__name__}: {error}"

    read_here(worth_workers)
    if todo:  # worth worker processes
        reading.workers = clip_workers(len(todo), pool=pool)
    helpers, ready, asked = None, [], time.perf_counter()
    try:
        if reading.workers > 1:
            try:  # a new pool starts one worker with each of these
                helpers = helper_pool(reading.workers) if pool is None else pool
                ready = [helpers.submit(_ready) for _ in range(reading.workers)]
            except WORKERS_FAIL as error:
                workers_stopped(error)
        if ready:
            read_here(lambda: any(answer.done() for answer in ready))
            if todo:  # one is ready and clips are left for them
                reading.ready_s = time.perf_counter() - asked
            left = list(todo)
            todo.clear()
            with closing(bounded_results(helpers, _read_clip, map(arguments, left), reading.workers)) as results:
                for k in left:
                    try:
                        found = next(results)
                    except WORKERS_FAIL as error:
                        workers_stopped(error)
                        todo.extend(unread for unread in left if np.isnan(reading.seconds[unread]))
                        break
                    take(k, found)
    finally:
        if pool is None and helpers is not None:  # not waited for: workers still starting end by themselves
            helpers.shutdown(wait=False, cancel_futures=True)
    read_here(lambda: False)  # the rest on this thread too: no second process allowed, or the workers stopped
    for k in range(n):  # as detect_layer names them: per layer the first file, in the images' order
        for layer in layers[k]:
            reading.layers.setdefault(layer, Path(records[k].oas_path).name)
    return clips, reading


def read_by(reading: ClipReading) -> str:
    """Who read the design clips, in words (clip_reading_text): this thread, or it and the worker processes; and why
    no worker process read any, where the clips were worth it."""
    read = int(np.isfinite(reading.seconds).sum())
    if reading.alone < read:
        return (f"{reading.alone} on this thread and {read - reading.alone} by {reading.workers} worker processes, "
                f"ready after {reading.ready_s:.1f} s (the steps' seconds add up over the processes: more than the "
                f"time that passed)")
    why = ""
    if reading.stopped:
        why = f" ({reading.workers} worker processes were asked for and stopped before they had read one)"
    elif reading.workers == 1:
        why = " (no worker processes: the clips left, the CPU and the free memory allowed only one)"
    elif reading.workers > 1:
        why = f" ({reading.workers} worker processes were asked for and not ready before the last clip was read)"
    return f"all {read} on this thread, one after the other{why}"


def clip_reading_text(reading: ClipReading, tile_ids: list[str], sizes: np.ndarray, machine: MachineLoad,
                      memory_before) -> list[str]:
    """Where the time of reading the design clips went (read_clips), in words, one line each: who read the clips and
    the steps' seconds over all clips; what the clips hold; the slowest clip with its own steps and counts; the
    machine's CPU and memory meanwhile (machine: MachineLoad made when the reading started; memory_before:
    memory_gb() then); the step that took the most."""
    if not np.isfinite(reading.seconds).any():
        return []
    steps = {step: reading.work.seconds.get(step, 0.0) for step in CLIP_STEPS}
    counts = {name: reading.work.counts.get(name, 0)
              for name in ("shapes drawn", "shapes merged", "outlines", "corners", "edge points along the outlines",
                           "edge points kept")}
    k = int(np.nanargmax(reading.seconds))
    slowest_s, slowest_counts = reading.logs[k]
    before = ("unknown" if memory_before is None else
              f"RAM in use {memory_before[0]:.0f} of {memory_before[1]:.0f} GB, committed {memory_before[2]:.0f} of "
              f"{memory_before[3]:.0f} GB")
    longest = max(steps, key=steps.get)
    stopped = [f"!! The worker processes stopped reading the design clips ({reading.stopped}): this thread read "
               f"the clips left"] if reading.stopped else []
    return stopped + [
        f"Design clips read, {read_by(reading)}: "
        + ", ".join(f"{step} {seconds:.1f} s" for step, seconds in steps.items()),
        f"Design clips hold: {reading.file_bytes / 2 ** 20:.1f} MiB of files; {counts['shapes drawn']} shapes drawn, "
        f"{counts['shapes merged']} after merging, {counts['outlines']} outlines with {counts['corners']} corners; "
        f"{counts['edge points along the outlines']} edge points along them, {counts['edge points kept']} of them "
        f"inside the fields; one clip's shapes reach up to {reading.extent_nm / 1000:.2f} µm across (fields up to "
        f"{sizes.max() / 1000:.2f} µm)",
        f"Design clips: median {np.nanmedian(reading.seconds):.2f} s per clip; slowest {tile_ids[k]} "
        f"{reading.seconds[k]:.1f} s ("
        + ", ".join(f"{step} {seconds:.1f} s" for step, seconds in slowest_s.items()) + "; "
        + ", ".join(f"{name} {value}" for name, value in slowest_counts.items()) + ")",
        f"Design clips: the machine while they were read: {machine.text() or 'unknown'} (at the start: {before})",
        f"Design clips read, slowest step: {longest} ({steps[longest]:.1f} s of {sum(steps.values()):.1f} s)"]


def named(ids: list[str], most: int = 10) -> str:
    """Some names of a list, for a log line."""
    return f"{ids[:most]}{' ...' if len(ids) > most else ''}"


def tone_text(tone: int, fit, tile_id: str) -> str:
    """Which way the design clips draw (contour_design.clip_tone, D207), in words."""
    if fit is None:
        return (f"!! Which way the design clips draw could not be told: the contours of {tile_id} lie on its clip "
                f"nowhere; taken as drawing the patterns")
    where = (f"told on {tile_id}: its contours lie {fit.rms_nm:.2f} nm from its clip across the edges (rms), "
             f"{fit.pairs} edge points paired")
    if tone == 0:
        return (f"!! Which way the design clips draw could not be told: on {tile_id} its clip fits either way as well; "
                f"taken as drawing the patterns (their edges facing as the contours')")
    return (f"The design clips draw {'the patterns' if tone == 1 else 'the area around the patterns'} (their edges "
            f"face {'as' if tone == 1 else 'against'} the contours'), {where}")


def stitched_clips(clips: list, centers: np.ndarray, sizes: np.ndarray, tile_ids: list[str], s: Settings,
                   pixel_nm: float, record, timing: StepLog, progress) -> np.ndarray:
    """The design clips placed by their outlines the way s.contour_stitching says, as the images are by their contours
    (placed_images; D207, D220), up to design_max_match_nm: the files do not quite agree in their overlaps (D30).
    clips: per image its contour_design.DesignEdges or None. Logs how; returns their corrections ((n, 2) nm; NaN: no
    clip, or not placed)."""
    empty, unsure = EdgePoints(np.empty((0, 2)), np.empty((0, 2)), pixel_nm), []
    edges = [empty if c is None else c.moved(centers[k]) for k, c in enumerate(clips)]
    if s.contour_stitching == ALL_AT_ONCE:
        found = placed_all_at_once(
            edges, centers, sizes, s.design_max_match_nm, pixel_nm,
            lambda done, total: progress(done / total, f"Stitching the design clips: overlap {done} of {total}"),
            log=timing)
        # drawn outlines have no noise: a clip that fits in one place only is sure of it, however few edges say so
        several = {c.tile for c in found.choices if c.positions > 1 or not c.pairs}
        found = replace(found, doubtful=[k for k in found.doubtful if k in several])
        corrections, unsure = found.corrections, all_at_once_text(found, tile_ids, "design clip")
    else:
        corrections, _ = placed_by_contours(
            edges, centers, sizes, s.design_max_match_nm, pixel_nm,
            lambda placed, total: progress(placed / total, f"Placing design clip {placed} of {total}"), log=timing)
    record(design_stitching_text(s, corrections, clips, tile_ids))
    for line in unsure:
        record(line)
    return corrections


def design_stitching_text(s: Settings, corrections: np.ndarray, clips: list, tile_ids: list[str]) -> str:
    """How the design clips were stitched by their outlines (D207), in words: how many placed, which way
    (s.contour_stitching) and how far they moved, those with a clip not placed (with !!)."""
    with_clip = [k for k, c in enumerate(clips) if c is not None]
    placed = [k for k in with_clip if not np.isnan(corrections[k, 0])]
    moved = np.linalg.norm(corrections[placed], axis=1).max() if placed else 0.0
    text = (f"Design clips stitched by their outlines: {len(placed)} of {len(with_clip)} placed, {s.contour_stitching} "
            f"(search {s.design_max_match_nm:g} nm, design_max_match_nm), moved by up to {moved:.1f} nm")
    unplaced = [tile_ids[k] for k in with_clip if k not in placed]
    if unplaced:
        text += (f"\n!! {len(unplaced)} design clip(s) NOT STITCHED (too few edges shared with a placed neighbour's "
                 f"clip), so their images are not compared with the design: {named(unplaced)}")
    return text


def joined_text(joined: JoinedOutlines, radius_nm: float) -> list[str]:
    """How the clips' outlines were joined across the clips (contour_units.joined_outlines), in words: the stretches
    and the outlines they make, the stretches cut by a clip's frame and how many go on in a neighbour's clip, how far
    apart two clips draw the same edge; with !! the cut stretches that should go on in a neighbour's clip and do not."""
    apart = np.abs(joined.apart)
    same = (f"where two clips draw the same edge, the two lie {np.median(apart):.2f} nm apart (median), "
            f"{np.percentile(apart, 95):.2f} nm for 1 in 20" if len(apart) else "no edge is drawn by two clips")
    lines = [f"Design outlines across the clips: {joined.stretches} stretches of outline in {len(joined.clips.boxes)} "
             f"clips -> {len(np.unique(joined.outline))} outlines of the stitched design. {joined.cut} stretches end "
             f"at a clip's frame: {joined.going_on} go on in a neighbour's clip, "
             f"{joined.cut - joined.going_on - joined.unjoined} end where no other clip reaches; {same}"]
    if joined.unjoined:
        lines.append(f"!! {joined.unjoined} stretches end inside a neighbour's field, yet its clip draws no such edge "
                     f"within group_radius_nm {radius_nm:g} nm: those patterns stay cut there (clips that do not "
                     f"agree; raise group_radius_nm?)")
    return lines


def design_placement_text(placed: DesignPlacement, tile_ids: list[str], neighbours: list[tuple[int, int]],
                          s: Settings) -> list[str]:
    """Where every image's design was placed on its contours (contour_design.design_offsets, D207), in words: how many,
    how, the offsets and how well the edges lie on the design; with !! the images not placed, those whose edges lie on
    their design for less than half, and neighbours whose offsets differ by more than design_tolerance_nm."""
    n, ok = len(tile_ids), ~np.isnan(placed.offsets[:, 0])
    lines = []
    if ok.any():
        offset, share = placed.offsets[ok], placed.paired[ok] / np.maximum(placed.compared[ok], 1)
        middle, low, high = np.median(offset, axis=0), offset.min(axis=0), offset.max(axis=0)
        lines.append(f"Design placed on the contours: {ok.sum()} of {n} images, {int((ok & ~placed.own).sum())} "
                     f"following their neighbours, {int((ok & placed.own).sum())} matched on their own (the first of "
                     f"each group of neighbours, and any not following them); {int((placed.directions[ok] == 1).sum())} "
                     f"by straight edges only (along them: as their neighbours)")
        lines.append(f"Offset SEM − design: median ({middle[0]:.1f}, {middle[1]:.1f}) nm, x {low[0]:.1f} to "
                     f"{high[0]:.1f}, y {low[1]:.1f} to {high[1]:.1f} nm; median {np.median(share):.0%} of an image's "
                     f"edge points lie within {s.design_tolerance_nm:g} nm of its design, "
                     f"{np.nanmedian(placed.rms_nm[ok]):.2f} nm from it across the edges (rms, median over the images)")
    tied = [tile_ids[k] for k in np.flatnonzero(ok & placed.own & (placed.positions > 1))]
    if tied:
        lines.append(f"{len(tied)} image(s) matched on their own fit several copies of a repeating pattern as well: the "
                     f"nearest was taken (any copy will do against the design; the neighbours follow it): {named(tied)}")
    if placed.skipped:
        lines.append(f"!! {len(placed.skipped)} image(s) NOT PLACED on their design: "
                     f"{ {tile_ids[k]: why for k, why in list(placed.skipped.items())[:10]} }"
                     f"{' ...' if len(placed.skipped) > 10 else ''}")
    loose = [tile_ids[k] for k in np.flatnonzero(ok) if placed.paired[k] < MIN_FOLLOWED * placed.compared[k]]
    if loose:
        lines.append(f"!! Under half of the edge points lie on the design in {len(loose)} image(s) (contours the design "
                     f"does not have, or the design placed wrong): {named(loose)}")
    steps = [(tile_ids[i], tile_ids[j]) for i, j in neighbours if ok[i] and ok[j]
             and np.linalg.norm(placed.offsets[i] - placed.offsets[j]) > s.design_tolerance_nm]
    if steps:
        lines.append(f"!! The offset from the design steps by more than design_tolerance_nm between {len(steps)} pair(s) "
                     f"of neighbouring images (one stitched off the other, or matched on its own): {named(steps)}")
    return lines


def units_text(units: Units) -> str:
    """The units the patterns are measured in (contour_units.design_units, D216), in words."""
    kind = np.bincount(units.kind, minlength=3)
    return (f"Patterns to measure: {len(units.kind)} units = {kind[WHOLE]} whole patterns (no longer than one image, "
            f"their outline facing both ways along both axes), {kind[PIECE]} pieces of {units.long} longer patterns, "
            f"{kind[TOGETHER]} pieces measured together (outlines that face one way on their own); {units.one_way} "
            f"left facing one way only. Pieces up to {units.piece_nm:g} nm (piece_nm)")


def unit_text(fits: UnitFits, tile_ids: list[str], s: Settings) -> list[str]:
    """Every unit measured against the contours of the images that see it (contour_units.measured_units, D216), in
    words: how many measured both ways, across only (along x, y or oblique) or not, how many from several images;
    their shifts less their images' offsets and their growth; how far apart two images put the same unit's contour;
    how much of the contours lies on the design; with !! the images with whole patterns that have no contour."""
    both, one = fits.directions == 2, fits.directions == 1
    few = fits.pairs < MIN_OUTLINE_PAIRS
    none = ~both & ~one & ~few
    along_x = one & (np.abs(fits.across[:, 1]) <= AXIS_TOLERANCE)
    along_y = one & (np.abs(fits.across[:, 0]) <= AXIS_TOLERANCE)
    several = (both | one) & (fits.images > 1)
    lines = [f"Patterns against their design: {both.sum()} measured both ways, {one.sum()} across only (x "
             f"{along_x.sum()}, y {along_y.sum()}, oblique {(one & ~along_x & ~along_y).sum()}), {none.sum()} not "
             f"measured (their edges face one way only), {few.sum()} with under {MIN_OUTLINE_PAIRS} contour edge "
             f"points ({(fits.pairs == 0).sum()} with none); {several.sum()} of those measured took their edges from "
             f"several images"]

    def spread(values: np.ndarray) -> str:  # median and robust sigma
        middle = np.median(values)
        return f"{middle:.2f} ± {1.4826 * np.median(np.abs(values - middle)):.2f}"
    if both.any():
        within = fits.shift[both] - fits.offset[both]
        lines.append(f"Measured both ways (median ± robust sigma): shift from the design less its images' offset x "
                     f"{spread(within[:, 0])} nm, y {spread(within[:, 1])} nm; the contour edges lie "
                     f"{spread(fits.growth[both])} nm outside the design edges (negative: inside); "
                     f"{spread(fits.rms_nm[both])} nm across the edges left after the fit")
    if one.any():
        within = fits.shift_across[one] - (fits.offset[one] * fits.across[one]).sum(axis=1)
        lines.append(f"Measured across only (median ± robust sigma): shift across less its images' offset "
                     f"{spread(within)} nm; the contour edges lie {spread(fits.growth[one])} nm outside the design "
                     f"edges (negative: inside)")
    by_unit = fits.seen_unit[np.isin(fits.seen_unit, np.flatnonzero(several))]
    if len(by_unit):
        left = fits.seen_left[np.isin(fits.seen_unit, np.flatnonzero(several))]
        apart = np.maximum.reduceat(left, np.r_[0, np.flatnonzero(np.diff(by_unit)) + 1]) - \
            np.minimum.reduceat(left, np.r_[0, np.flatnonzero(np.diff(by_unit)) + 1])
        lines.append(f"Measured from several images: on the same unit, two images' contours lie {np.median(apart):.2f} "
                     f"nm apart (the difference of their mean distance left by the fit; median over the units), "
                     f"{apart.max():.2f} nm at most")
    counted = fits.edge_points > 0
    if counted.any():
        share = np.median(fits.on_design[counted] / fits.edge_points[counted])
        lines.append(f"Contour edge points: median {share:.0%} of an image's lie on a design edge (the rest on none "
                     f"within {s.design_tolerance_nm:g} nm: contours the design does not have)")
    if s.corner_margin_nm > 0:
        lines.append(f"Corners: {fits.near_corner.sum()} of {fits.on_design.sum()} contour edge points lie on a design "
                     f"edge within corner_margin_nm {s.corner_margin_nm:g} nm of a corner, left out of the fits")
    without = {tile_ids[k]: int(fits.missing[k]) for k in np.flatnonzero(fits.missing)}
    if without:
        lines.append(f"!! {len(without)} image(s) with whole patterns in their field that have no contour (a pattern "
                     f"missing, or not found): {dict(list(without.items())[:10])}{' ...' if len(without) > 10 else ''}")
    lines.append(f"Pairs retained: {fits.pairs_bytes / 2 ** 30:.3f} GiB")
    return lines


def design_side_text(counts: list[dict], tile_ids: list[str], search_nm: float) -> list[str]:
    """The run's lines on the inner side from the design (D199), from every image's log counts (side_counts)."""
    def named(ids: list[str]) -> str:
        return f"{ids[:10]}{' ...' if len(ids) > 10 else ''}"

    def total(name: str) -> int:
        return int(sum(c.get(f"design side: {name}", 0) for c in counts))
    no_clip = [t for t, c in zip(tile_ids, counts) if c.get("design side: no clip")]
    on_band = {t: c["design side: on band"] for t, c in zip(tile_ids, counts) if "design side: on band" in c}
    not_placed = [t for t, share in on_band.items() if np.isnan(share)]
    placed = {t: share for t, share in on_band.items() if not np.isnan(share)}
    emptied = [t for t, c in zip(tile_ids, counts) if t in placed and c["design side: kept"] == 0]
    loose = [t for t, share in placed.items() if share < 0.5]
    drawn_around = [t for t, c in zip(tile_ids, counts) if c.get("design side: reversed")]
    median = f"; median share of the clip's outline on the white band {np.median(list(placed.values())):.0%}" \
        if placed else ""
    lines = [f"Inner side from the design: {len(placed)} of {len(tile_ids)} images placed on their clip{median}; "
             f"{total('kept')} regions kept as the insides of the patterns, {total('dropped')} left out as "
             f"background; {total('unsure')} regions only partly covered by the clip (a third to two thirds); the "
             f"clip draws the area around the patterns in {len(drawn_around)} image(s)"]
    if no_clip:
        lines.append(f"!! Inner side from the design: no .oas clip for {len(no_clip)} image(s), both sides of every "
                     f"band kept there: {named(no_clip)}")
    if not_placed:
        lines.append(f"!! Inner side from the design: the clip has no outline (nothing drawn, or all) in "
                     f"{len(not_placed)} image(s), both sides of every band kept there: {named(not_placed)}")
    if emptied:
        lines.append(f"!! Inner side from the design: no region kept in {len(emptied)} image(s): {named(emptied)}")
    if loose:
        lines.append(f"!! Inner side from the design: under half of the clip's outline lies on the white band in "
                     f"{len(loose)} image(s), so the clip may be placed wrong (more than {search_nm:g} nm off, or "
                     f"another pattern): {named(loose)}")
    return lines


def contour_stitching_text(s: Settings, choices: list, corrections: np.ndarray, n: int, seconds: float) -> str:
    """How the n images were placed by their contours, in words: how many, which way (s.contour_stitching), and how
    many of them the edges fixed both ways or across straight edges only."""
    placed = n - int(np.isnan(corrections[:, 0]).sum())
    moved = np.linalg.norm([c.correction for c in choices], axis=1) if choices else np.zeros(1)
    return (f"Stitching by contours: {placed} of {n} images placed in {seconds:.1f} s, {s.contour_stitching} (search "
            f"{s.max_match_nm:g} nm, max_match_nm), moved by up to {moved.max():.1f} nm. "
            f"{sum(c.directions == 2 for c in choices)} placed both ways by their edges; "
            f"{sum(c.directions == 1 for c in choices)} across straight edges only, along them left at the stage "
            f"position.")


def tied_text(choices: list, tile_ids: list[str]) -> list[str]:
    """One image after the other: the images several positions fitted equally well, with !!; then how clearly the
    stage position chose for them: how far from it the position taken and the next one that fits as well lie (the
    image where the two are nearest alike named), and how far every image placed moved from its stage position."""
    tied = [c for c in choices if c.positions > 1]
    if not tied:
        return []
    names = named([tile_ids[c.tile] for c in tied], 20)
    lines = [f"!! {len(tied)} image(s) where positions apart fit equally well (a repeating pattern): the one nearest "
             f"the stage position was taken, which can be a whole pitch off: {names}"]
    taken = np.array([np.linalg.norm(c.correction) for c in tied])
    after = np.array([c.next_nm for c in tied])
    known = np.isfinite(after)
    if known.any():
        close = np.flatnonzero(known)[np.argmax(taken[known] / after[known])]
        every = np.linalg.norm([c.correction for c in choices], axis=1)
        lines.append(f"Those images: the position taken lies a median {np.median(taken):.1f} nm from the stage "
                     f"position (largest {taken.max():.1f}), the next one that fits as well a median "
                     f"{np.median(after[known]):.1f} nm (nearest {after[known].min():.1f}); the closest call "
                     f"{tile_ids[tied[close].tile]}, {taken[close]:.1f} against {after[close]:.1f} nm. Every image "
                     f"placed moved a median {np.median(every):.1f} nm from its stage position")
    return lines


def all_at_once_text(found: AllAtOnce, tile_ids: list[str], what: str = "image") -> list[str]:
    """All images (or what else was placed) at once: how many the stage position decided; with !! those whose position
    is not sure and the overlaps whose edges do not lie on each other in the end."""
    lines, open_to_edges = [], sum(c.positions > 1 for c in found.choices)
    if open_to_edges:
        lines.append(f"Stitching by contours: for {open_to_edges} {what}(s) the edges alone leave several positions "
                     f"open (a repeating pattern); the stage position decided between them")
    if found.doubtful:
        lines.append(f"!! {len(found.doubtful)} {what}(s) whose position is not sure: another one fits nearly as well "
                     f"(on a repeating pattern a whole pitch off), or their overlaps hold too few edges to tell, or "
                     f"none of them fits: {named([tile_ids[k] for k in found.doubtful], 20)}")
    if found.astray:
        astray = [f"{tile_ids[i]} / {tile_ids[j]}" for i, j in found.astray]
        lines.append(f"!! {len(astray)} overlap(s) whose edges do not lie on each other: the other overlaps put their "
                     f"two {what}s elsewhere: {named(astray, 20)}")
    return lines


def not_placed_text(corrections: np.ndarray, tile_ids: list[str]) -> list[str]:
    unplaced = [tile_ids[k] for k in np.flatnonzero(np.isnan(corrections[:, 0]))]
    return [f"!! {len(unplaced)} image(s) NOT PLACED (too few edges shared with a placed neighbour): "
            f"{named(unplaced, 20)}"] if unplaced else []


def placement_fingerprint(corrections: np.ndarray) -> str:
    """8 hex digits that two placements share when they place every image the same to 0.01 nm (NaN: not placed): the
    corrections rounded, hashed. Two corrections either side of a rounding boundary differ in it, rarely."""
    rounded = np.where(np.isnan(corrections), np.nan, np.round(corrections, 2) + 0.0)  # + 0.0: no -0.0
    return hashlib.sha1(np.ascontiguousarray(rounded, dtype=float).tobytes()).hexdigest()[:8]


def overlap_distance_text(distances: list, tile_ids: list[str]) -> str:
    """How far the edges of the overlaps lie apart after the stitching, in words: the typical and the largest."""
    compared = [d for d in distances if d.pairs]
    if not compared:
        return "!! No overlap with edges in both images: the stitching cannot be checked"
    rms = np.array([d.rms_nm for d in compared])
    worst = compared[int(np.argmax(rms))]
    return (f"Overlaps after the stitching: {len(compared)} with edges in both images; their edges lie "
            f"{np.median(rms):.2f} nm apart (rms across the edges, median over the overlaps), at most "
            f"{rms.max():.2f} nm ({tile_ids[worst.i]} / {tile_ids[worst.j]})")


def measure_contact_sizes(result: ReleaseResult, roi_width_nm: float = 0.0,
                          progress: Callable[[int, int], None] | None = None) -> ContactSizes:
    """Area, xCD and yCD of every contact (rows as result.design_nm) on the SEM contours and the .oas outlines,
    averaged over the tiles that saw it (analysis.merged_contact_sizes). Needs the run's tiles (keep_tiles).
    progress(done, total) after every tile."""
    if result.tiles is None:
        raise ValueError("Measuring the contact sizes needs the tiles of an image run in memory: restart the "
                         "analysis with the Contact size tab on")
    kept = result.tiles
    return merged_contact_sizes(kept.tiles, kept.contacts, kept.observations, result.settings, roi_width_nm, progress)


def file_numbers(names: list[str]) -> np.ndarray | None:
    """The number at the end of every name (e.g. CD000123 -> 123); None if a name has none or two are equal."""
    found = [re.search(r"(\d+)$", name) for name in names]
    if not all(found):
        return None
    numbers = np.array([int(f.group(1)) for f in found])
    return numbers if len(set(numbers.tolist())) == len(numbers) else None


@dataclass
class Scan:
    """How the images were measured (measured_scan, D192)."""
    stripe: np.ndarray     # (n_tiles,) stripe of each image, numbered in the order measured
    direction: np.ndarray  # (n_stripes, 2) unit vector along each stripe, its larger component positive
    pairs: set             # (i, j), i < j: the images measured one after the other whose fields overlap
    first_upward: bool     # the first stripe measured upward (settings.first_stripe_upward)


def measured_scan(names: list[str], centers, sizes, by_x: np.ndarray, s: Settings, log,
                  by_x_only: bool = False) -> Scan:
    """The stripes as measured, from the file numbers (measurement order, user): pipeline.measured_stripes and
    measured_pairs (D192), whichever way the stripes run; what was found logged (scan_text). Without distinct
    numbers, the stripes by centre x (by_x: pipeline.tile_stripes) as a vertical serpentine whose first stripe was
    measured as s.first_stripe_upward says (measurement_pairs), with a !! line. by_x_only (horizontal L/S, D170):
    as before D192, the stripes by centre x as a serpentine whose first stripe's direction comes from the file
    numbers (scan_direction). first_upward: whether the first stripe, if along y and of two images or more, was
    measured upward; else s.first_stripe_upward."""
    by_y = np.tile([0.0, 1.0], (by_x.max() + 1, 1))
    if by_x_only:
        log(f"{by_x.max() + 1} stripe(s)")
        upward = scan_direction(names, centers, by_x, s.first_stripe_upward, log)
        return Scan(by_x, by_y, measurement_pairs(centers, by_x, upward), upward)
    numbers = file_numbers(names)
    if numbers is None:
        stripe, direction, pairs = by_x, by_y, measurement_pairs(centers, by_x, s.first_stripe_upward)
    else:
        stripe, direction = measured_stripes(centers, sizes, numbers)
        pairs = measured_pairs(centers, sizes, numbers)
    if numbers is None:
        log(f"!! The file names carry no distinct numbers, so the measurement order is not known: "
            f"{stripe.max() + 1} stripe(s) taken by centre x, as a serpentine whose first stripe was measured "
            f"{'upward' if s.first_stripe_upward else 'downward'}")
        return Scan(stripe, direction, pairs, s.first_stripe_upward)
    log(scan_text(centers, stripe, direction, numbers))
    upward = stripe_directions(centers, stripe, numbers)[0]
    along_y = abs(direction[0, 1]) > abs(direction[0, 0])
    return Scan(stripe, direction, pairs, upward if upward is not None and along_y else s.first_stripe_upward)


SENSES = {("x", True): "left to right", ("x", False): "right to left", ("y", True): "upward", ("y", False): "downward"}


def scan_text(centers, stripe, direction, order) -> str:
    """The stripes found, for the log: how many, along which axis, and which way each was measured (order: the
    file numbers), e.g. 'Scan (file numbers): 4 stripes along x, each measured left to right'."""
    axes = ["x" if abs(d[0]) > abs(d[1]) else "y" for d in direction]
    n = len(direction)
    if len(set(axes)) > 1:  # a cell frame
        return f"Scan (file numbers): {n} stripes, {axes.count('x')} along x and {axes.count('y')} along y"
    senses = []  # per stripe of two images or more: measured towards +direction
    for k, d in enumerate(direction):
        tiles = np.flatnonzero(stripe == k)
        travel = (centers[tiles[np.argmax(order[tiles])]] - centers[tiles[np.argmin(order[tiles])]]) @ d
        if len(tiles) > 1 and travel != 0:
            senses.append(bool(travel > 0))
    text = f"Scan (file numbers): {n} stripe{'s' if n > 1 else ''} along {axes[0]}"
    if not senses:
        return text
    if len(set(senses)) == 1:
        return f"{text}, {'each ' if n > 1 else ''}measured {SENSES[axes[0], senses[0]]}"
    if all(a != b for a, b in zip(senses[:-1], senses[1:])):
        return f"{text}, serpentine, the first {SENSES[axes[0], senses[0]]}"
    return (f"{text}, {senses.count(True)} measured {SENSES[axes[0], True]} and {senses.count(False)} "
            f"{SENSES[axes[0], False]}")


def scan_direction(names: list[str], centers, stripe, fallback: bool, log) -> bool:
    """Horizontal L/S only (D170, unchanged by D192; D79): whether the first stripe was measured upward, from the
    file numbers (measurement order); logged. If the names have no distinct numbers, or the first stripe has one
    image, `fallback`. Stripes that do not alternate (not a serpentine) are logged with !!: the pairs between stripes
    in measurement order are then wrong. stripe: per tile, tile_stripes."""
    numbers = file_numbers(names)
    directions = stripe_directions(centers, stripe, numbers) if numbers is not None else [None]
    if directions[0] is None:
        log(f"!! Scan direction not known from the file names: first stripe taken as measured "
            f"{'upward' if fallback else 'downward'}")
        return fallback
    upward = directions[0]
    log(f"Scan: first stripe measured {'upward' if upward else 'downward'} (file numbers)")
    odd = [s + 1 for s, d in enumerate(directions) if d is not None and d != ((s % 2 == 0) == upward)]
    if odd:
        log(f"!! Stripe(s) {odd} do not alternate in direction: not a serpentine scan, so the pairs measured one after "
            f"the other between stripes are not known (matters only for 'measurement order first' and the slipped-pair "
            f"check)")
    return upward


def fitted_moving_window(observations: DesignErrors | Observations, contacts: MergedErrors | ReleaseResult,
                         stripe: np.ndarray, direction: np.ndarray, group: np.ndarray, group_direction: np.ndarray,
                         s: Settings, log) -> MovingWindowResult:
    """The moving-window affine along the direction of travel (D192). With s.moving_window_per_stripe each stripe's
    observations on their own, along the stripe's direction (D123); else per group of stripes lying side by side:
    one group (any serpentine or raster) on the merged contacts along its direction, several (a cell frame) each on
    its own images' observations, a contact seen by two groups the mean of both corrections. observations: their tile,
    sem_nm and design_nm; contacts: the merged contacts, their sem_nm, design_nm and members (the run holds them,
    calibrated, D193). stripe, group: per tile; direction: per stripe; group_direction: per group. A window of fewer
    than 3 contacts is skipped, its contacts corrected by the nearest window of their own stripe or group; one with
    none at all gets NaN; logged with !!. Pattern contours: the contacts measured one way only (their across, D217)
    give one value each."""
    window, step = s.moving_window_um * 1000, s.moving_step_um * 1000
    observed, merged = across_of(observations), across_of(contacts)
    if s.moving_window_per_stripe:  # every image by its own stripe's windows, on the observations (D123)
        moving = moving_window_per_stripe(observations.sem_nm, observations.design_nm, stripe[observations.tile],
                                          contacts.members, window, step, directions=direction, skip_sparse=True,
                                          across=observed)
        log(f"Moving-window affine per stripe: {len(moving.centres_nm)} windows in {len(set(moving.stripe))} "
            f"stripe(s)")
        skipped_in = np.unique(moving.skipped)
    elif len(group_direction) == 1:
        moving = moving_window_affine(contacts.sem_nm, contacts.design_nm, window, step, direction=group_direction[0],
                                      skip_sparse=True, across=merged)
        skipped_in = np.zeros(0, dtype=np.int64)
    else:
        moving = moving_window_per_group(observations.sem_nm, observations.design_nm, group[observations.tile],
                                         contacts.members, window, step, group_direction, skip_sparse=True,
                                         across=observed)
        log(f"Moving-window affine per group of stripes side by side: {len(moving.centres_nm)} windows in "
            f"{len(group_direction)} groups, each along its own stripes")
        skipped_in = np.unique(stripe[np.isin(group, moving.skipped)])
    if len(moving.skipped):
        where = f" in stripe(s) {', '.join(str(k + 1) for k in skipped_in)}" if len(skipped_in) else ""
        own = " of their own stripe" if s.moving_window_per_stripe else \
            " of their own stripes side by side" if len(group_direction) > 1 else ""
        text = (f"!! {len(moving.skipped)} moving window(s) of fewer than 3 contacts skipped{where}: their contacts "
                f"are corrected by the nearest window{own}")
        uncorrected = int((~corrected(moving)).sum())
        if uncorrected:
            text += f"; {uncorrected} contact(s) with no such window are not corrected (no error, not shown)"
        log(text)
    return moving


def across_of(points) -> np.ndarray | None:
    """The one way each contact or observation is measured (ReleaseResult.across, Observations.across), or None when
    every one is measured both ways (contact runs, MergedErrors, runs saved before)."""
    across = getattr(points, "across", None)
    return across if across is not None and len(across) else None


def ransac_calibration(sem_nm: np.ndarray, design_nm: np.ndarray, log,
                       progress: Callable[[float, str], None] = lambda fraction, stage: None,
                       across: np.ndarray | None = None) -> MovingWindowResult:
    """One affine SEM -> design for the whole run (D195): RANSAC (S7) on the merged contacts as they are, all stripes
    together, by the research pipeline's own search (fitting.ransac.ransac_affine_steps) with its settings: τ =
    RANSAC_THRESHOLD_NM (0.5 nm, fixed), seeded. Outliers are left out of the fit only: every contact keeps its
    residual G(SEM) − design. Held as one window, so that window_affine, tile_affines and every reader of the moving
    window take it, with the inlier mask. progress at the first search step, then at most every RANSAC_REPORT_S: there
    MaskReg's Cancel stops the search. The inliers are logged plainly: on contacts that are only stitched few may lie
    within τ, which is not an error, and τ is not to be changed (hence not ransac_affine, whose warning says it may be
    too tight). Pattern contours (D218): a contact measured one way only (across) is one value along that way, an
    inlier if within τ along it, and its residual that value (moving_window.one_way_residuals)."""
    across = one_way(across if across is not None and len(across) else None)
    steps = ransac_affine_steps(sem_nm, design_nm, RANSAC_THRESHOLD_NM, seed=RANSAC_SEED, across=across)
    found = ransac_result(reported_steps(steps, progress), sem_nm, design_nm)
    residuals, across_nm = (found.residuals, np.zeros(0)) if across is None else \
        one_way_residuals(found.residuals, across)
    n, fitted = len(found.inliers), int(found.inliers.sum())
    moving = MovingWindowResult(residuals, np.zeros(n, dtype=np.int64), found.reference[1:], found.model[None],
                                found.reference[None], np.array([fitted]), inliers=found.inliers, across_nm=across_nm)
    log(f"RANSAC affine ({found.iterations} sample{'s' if found.iterations != 1 else ''} drawn): "
        f"{ransac_text(moving, design_nm, across)}")
    return moving


def reported_steps(steps, progress):
    """The RANSAC steps passed on, with progress(fraction, stage) at the first search step, then at most every
    RANSAC_REPORT_S: the samples drawn of the number needed so far (which falls as better models are found)."""
    reported = -np.inf
    for step in steps:
        if step.stage == "search" and time.perf_counter() - reported >= RANSAC_REPORT_S:
            reported = time.perf_counter()
            needed = max(step.needed_iterations, step.iteration)
            progress(step.iteration / needed, f"RANSAC affine: sample {step.iteration} of {needed}")
        yield step


def ransac_text(m: MovingWindowResult, design_nm: np.ndarray, across: np.ndarray | None = None) -> str:
    """A RANSAC affine (ransac_calibration) in words: its inliers among the contacts and its terms as SPEC §8.2 reports
    them (geometry.affine.report_terms: translation in nm, magnification in ppm, rotation and orthogonality in degrees;
    each but the translations with how far it alone moves the furthest contact). across: the one way each contact is
    measured (pattern contours, D218): a term its inliers' values cannot tell is "not measured", never a number. Of an
    area calibrated on its own (calibrated_area, D228), its own contacts only."""
    own = corrected(m)
    n, fitted = int(own.sum()), int(m.inliers.sum())
    told = dict.fromkeys(TERMS, True)
    if across is not None and len(across) and np.isfinite(across[:, 0]).any():
        told = told_terms(design_nm[m.inliers] - m.references[0], across[m.inliers])
    terms = []
    for (label, value, edge), key in zip(report_terms(m.models[0], design_nm[own] - m.references[0]), TERMS):
        name, unit = label[:-1].split(" (")  # "Mx (ppm)" -> "Mx", "ppm"
        if not told[key]:
            terms.append(f"{name} not measured")
            continue
        text = f"{name} {value:+.6f}°" if unit == "°" else f"{name} {value:+.3f} {unit}"
        terms.append(text if name in ("Tx", "Ty") else f"{text} ({edge:.3f} nm at the furthest contact)")
    text = f"{fitted} of {n} contacts within {RANSAC_THRESHOLD_NM:g} nm of it (inliers, {fitted / n:.1%}), fitted on them"
    if fitted < n:
        text += f"; the other {n - fitted} are left out of the fit only and keep their errors"
    return f"{text}. " + ", ".join(terms)


def stitch_sem(sem_points, centers, sizes, pairs: set, s: Settings, log,
               tile_ids) -> tuple[StitchResult, list[tuple[int, int]]]:
    """The SEM stitching over all overlaps, per s.stitch_method: paired at the nominal placement, guided by the
    stitching in measurement order (pairs: the images measured one after the other, Scan.pairs), or image by image
    after its placement (stitch_image_by_image, D133, D139; fingerprint: placed by the residuals, D144); and the
    overlaps it got wrong (checked_overlaps; logged): fitted away from the shift the measurement order predicts by
    more than max_match_nm (one row off?), or, image by image, not lining up where the stitching placed their images
    (D137)."""
    if s.stitch_method in BY_IMAGE:
        reference = placement_guide(sem_points, centers, sizes, s, log, "SEM")
        stitch = stitch_image_by_image(sem_points, centers, sizes, reference, s.outlier_factor, s.min_matched,
                                       label="SEM, all overlaps")
        method = f"{s.stitch_method} ({placement_text(reference)})"
    else:
        reference = stitch_tiles(sem_points, centers, sizes, s.max_match_nm, s.outlier_factor, s.min_matched,
                                 label="SEM, measurement order", only_pairs=pairs).corrections
        guide = reference if s.stitch_method == "measurement order first" else None
        stitch = stitch_tiles(sem_points, centers, sizes, s.max_match_nm, s.outlier_factor, s.min_matched,
                              label="SEM, all overlaps", guide=guide)
        method = s.stitch_method
    log(f"Stitching method: {method}")
    report_stitching(log, "SEM", stitch, tile_ids)
    return stitch, checked_overlaps(sem_points, centers, sizes, stitch, reference, s, log, tile_ids)


def stitch_pinned(sem_points, centers, sizes, pairs: set, s: Settings, log, tile_ids,
                  offsets: np.ndarray) -> tuple[StitchResult, list[tuple[int, int]]]:
    """stitch_sem with every image starting from its stage position moved by its offset ((n_tiles, 2) nm: its pin's,
    D196; 0 where none): the one place pins act. Every method, the reference stitched in measurement order, the
    slipped-pair check and the guide take the moved points, as they take the stage positions without pins, so each
    pairs, scores and breaks its ties from there. The result is told from the stage positions (stitch_from_stage).
    Without an offset: stitch_sem as it is."""
    if not offsets.any():
        return stitch_sem(sem_points, centers, sizes, pairs, s, log, tile_ids)
    moved = [p + o for p, o in zip(sem_points, offsets)]
    stitch, slipped = stitch_sem(moved, centers, sizes, pairs, s, log, tile_ids)
    return stitch_from_stage(stitch, offsets), slipped


def stitch_from_stage(stitch: StitchResult, offsets: np.ndarray) -> StitchResult:
    """A stitching of the images moved by `offsets` (stitch_pinned) told from their stage positions: each correction
    plus its image's offset, less the offsets' mean over the images placed (the corrections average zero, as every
    stitching's); each used overlap's fitted shift B − A and centre as at the stage positions. Which contacts paired,
    the overlaps left out and their counts do not depend on where the images started."""
    placed = np.isfinite(stitch.corrections[:, 0])
    common = offsets[placed].mean(axis=0) if placed.any() else np.zeros(2)
    pairs = [replace(p, fit=replace(p.fit, shift=p.fit.shift - (offsets[p.j] - offsets[p.i]),
                                    center=p.fit.center - offsets[p.i])) for p in stitch.pairs]
    return StitchResult(pairs, stitch.rejected, stitch.corrections + offsets - common)


def pins_not_for(kind: str, s: Settings) -> str:
    """Why pins (D196) are not for a run of this kind of folder and pattern, in one sentence; '' for image folders of
    contacts, the only ones they are for."""
    if kind != "images":
        return ("A contour CSV's rows are already paired with the design, so moving an image on its SEM side alone "
                "would put it a pitch off its own design.")
    if s.pattern == HORIZONTAL_LS:
        return "Horizontal L/S stitches the heights of its centres by a stitching of its own."
    if s.pattern == "contours":
        return "Pattern contours stitches the images by their contours, a stitching of its own."
    return ""


def measurement_order(names: list[str]) -> np.ndarray:
    """The measurement order of the images: their file numbers (file_numbers); without distinct numbers, the order of
    the image list."""
    numbers = file_numbers(names)
    return np.arange(len(names)) if numbers is None else numbers


def pinned_offsets(pins: list[Pin], files: list[str], stripe: np.ndarray, order: np.ndarray, log) -> np.ndarray:
    """(n_tiles, 2) where each image's SEM stitching starts from, from its stage position (D196): the offset of the pin
    covering it (pins.pin_sources; files: each image's file name; stripe, order: the run's stripes and measurement
    order), 0 where none does. Logged: each pin applied, with its offset and what it covers; in one line those whose
    image is not in the run (kept, not applied)."""
    source = pin_sources(pins, files, stripe, order)
    at = {name: k for k, name in enumerate(files)}
    for n, pin in enumerate(pins):
        if pin.image in at:
            log(f"Aligned by hand: {pin.image}, its stitching started {offset_text(pin.offset_nm)} from its stage "
                f"position; covers {cover_text(pin, int((source == n).sum()), int(stripe[at[pin.image]]))}")
    missing = [pin.image for pin in pins if pin.image not in at]
    if missing:
        log(f"{len(missing)} pin(s) kept, not applied (their images are not in this run): {missing}")
    return pin_offsets(pins, source)


def pin_sources_in(r: ReleaseResult) -> np.ndarray:
    """(n_tiles,) per tile of the run the pin (index into r.pins) its SEM stitching started from, as analyse_folder
    applied them (pins.pin_sources); -1: none, every tile of a run pins are not for (pins_not_for)."""
    if not r.pins or pins_not_for(r.kind, r.settings):
        return np.full(len(r.tile_ids), -1)
    return pin_sources(r.pins, [Path(p).name for p in r.image_paths], r.stripe,
                       measurement_order([Path(p).stem for p in r.image_paths]))


def stitching_points(r: ReleaseResult) -> list[np.ndarray]:
    """Per tile its SEM points as the stitching was given them (D196): at its stage position (sem_points), moved by
    the offset of the pin covering it."""
    offsets = pin_offsets(r.pins, pin_sources_in(r))
    return [p + o if o.any() else p for p, o in zip(r.sem_points, offsets)]


def in_image_corrected(sem_points: list[np.ndarray], observations: DesignErrors, image_centers: np.ndarray,
                       s: Settings, log) -> tuple[list[np.ndarray], IntrafieldMap | None]:
    """The SEM points (per tile, mask nm) with the distortion shared by all images removed (D53, D141; the formula of
    D145), and its map, measured on observations (every tile's contacts paired with
    its design at the nominal placement); image_centers: (n_tiles, 2), mask nm. Without image centres (contour CSVs
    without DesignX, DesignY), without an image of 3 paired contacts or with a formula the contacts cannot determine,
    the points as they are and None (logged with !!)."""
    if np.isnan(image_centers).any():
        log("!! No image centres (contour CSVs without DesignX, DesignY): the in-image correction is left out")
        return sem_points, None
    if np.bincount(observations.tile, minlength=len(sem_points)).max() < 3:
        log("!! No image has 3 contacts paired with its design: the in-image correction is left out")
        return sem_points, None
    m = in_image_map(observations, image_centers, s, log)
    if m is None:
        return sem_points, None
    log(f"In-image correction: formula of order {s.in_image_order} from {m.images} of {len(sem_points)} images, "
        f"up to {np.abs(m.shift_nm).max():.3f} nm")
    return [correct_points(p, c, m) for p, c in zip(sem_points, image_centers)], m



def window_affine(moving: MovingWindowResult, window: int) -> np.ndarray:
    """(3, 3) the affine of one moving window, SEM -> design, in mask nm (its model is fitted about its reference)."""
    model, reference = moving.models[window], moving.references[window]
    absolute = model.copy()
    absolute[:2, 2] = model[:2, 2] + reference - model[:2, :2] @ reference
    return absolute


def tile_affines(r: ReleaseResult) -> np.ndarray:
    """(n_tiles, 3, 3) per tile the moving-window affine that corrects its image as a whole (window_affine), mask nm,
    for the Stitching tab's placement Stitched + affine (D142): the window whose centre is nearest the tile's stitched
    design centre along the windows' direction (D192; y in runs before), among the windows of the tile's own stripe if
    they were fitted per stripe (D123), of its own group of stripes side by side if the groups were fitted apart.
    Each contact's error uses the window nearest its own design position, so a contact near a step between two
    windows may have been corrected by the other one. No window of its own (a stripe or group without a window of 3
    contacts, D192): no correction. A run calibrated by the RANSAC affine (D195) holds it as its one window: every tile
    by that affine, as every contact's error."""
    m = r.moving
    design_shift = np.nan_to_num(placement_corrections(r.stitch.corrections, r.design_stitch.corrections)["mean"][1])
    centre = r.centers + design_shift
    windows_of, tile_part = (m.stripe, r.stripe) if len(m.stripe) else (m.group, r.group)
    affines = []
    for k in range(len(r.centers)):
        windows = np.arange(len(m.centres_nm))
        if len(windows_of) and (windows_of == tile_part[k]).any():
            windows = windows[windows_of == tile_part[k]]
        elif len(windows_of) and (r.analysis >= 11 or r.horizontal_ls and r.analysis >= 10):
            windows = windows[:0]  # its stripe or group has no window: no correction
        if not len(windows):
            affines.append(np.eye(3))
            continue
        # its centre along each window's direction, as the windows' positions are (moving_window.position_along)
        along = centre[k, 1] if not len(m.direction) else \
            centre[k, 0] * m.direction[windows, 0] + centre[k, 1] * m.direction[windows, 1]
        affines.append(window_affine(m, windows[np.argmin(np.abs(m.centres_nm[windows] - along))]))
    return np.array(affines)


def area_tile_affines(r: ReleaseResult, fits: list[MovingWindowResult]) -> np.ndarray:
    """tile_affines while areas calibrated on their own (calibrated_area, D228) are shown: a tile with contacts of an
    area by that area's affine (of several areas, the one holding most of its contacts), any other tile by the run's."""
    affines = tile_affines(r)
    if not fits:
        return affines
    of_contact = np.repeat(np.arange(len(r.members)), [len(m) for m in r.members])
    tile = r.observations.tile[np.concatenate(r.members)]  # the tile of each contact's observations
    count = np.array([np.bincount(tile[corrected(m)[of_contact]], minlength=len(affines)) for m in fits])
    for k, m in enumerate(fits):
        mine = (count.argmax(axis=0) == k) & (count[k] > 0)
        if mine.any():
            affines[mine] = tile_affines(replace(r, moving=m))[mine]
    return affines


def read_design_images(result: ReleaseResult, progress: Callable[[float, str], None] = lambda fraction, stage: None
                       ) -> list[np.ndarray | None]:
    """The design pattern for display: per tile, its .oas contacts (drawn_outlines) filled into a uint8 mask
    (1 = contact, rows down, like an SEM image) covering the tile's field of view; None for a tile without an .oas.
    Realigned tiles (their design is cut from every file) show their own file in normal tone, as the realignment
    reads it. Pixels per tile side from IMAGE_BUDGET_PX, at most 1024."""
    s, n = result.settings, len(result.oas_paths)
    side = int(min(1024, np.sqrt(IMAGE_BUDGET_PX / max(n, 1))))
    masks = []
    for k, (path, fov) in enumerate(zip(result.oas_paths, result.sizes)):
        if not path:
            masks.append(None)
        else:
            pixel_nm = fov[0] / side
            shape = (max(1, round(fov[1] / pixel_nm)), side)
            mask = np.zeros(shape, np.uint8)
            layout, layer = load_layout(path), (s.layer, s.datatype)
            if result.horizontal_ls and layer not in list_layers(layout):
                outlines = []
            elif s.realign or result.horizontal_ls:
                outlines = contact_outlines(layout, *layer)
            else:
                outlines = drawn_outlines(layout, layer, fov, result.design_points[k] - result.oas_centers[k])
            polygons = [np.round(tile_nm_to_pixel(o, shape, pixel_nm) * 16).astype(np.int32) for o in outlines]
            if polygons:
                cv2.fillPoly(mask, polygons, 1, shift=4)  # 4 fractional bits: sub-pixel edges
            masks.append(mask)
        progress((k + 1) / n, f"Reading design {k + 1} of {n}")
    return masks


def drawn_outlines(layout, layer: tuple[int, int], fov_nm, centres_nm: np.ndarray) -> list[np.ndarray]:
    """The contacts of one tile's .oas to draw, as outlines in tile-local nm: its merged shapes as drawn (normal
    tone), or, if the analysis read the file tone reversed, its holes. A reversed file draws the area around the
    holes, and filling that shape gave a solid block (D106). The tone is the one whose contacts are the tile's
    design centres (centres_nm, tile-local nm: what the analysis kept; choose_design_contacts picked the tone)."""
    drawn = contact_outlines(layout, *layer)
    if same_contacts(outlines_inside_frame(drawn, fov_nm), centres_nm):
        return drawn
    holes = design_outlines(layout, layer, fov_nm, tone_reversed=True)
    return holes if same_contacts(holes, centres_nm) else drawn


def same_contacts(outlines: list[np.ndarray], centres_nm: np.ndarray) -> bool:
    """Whether the outlines are the contacts at centres_nm: as many, every centre within 1 nm of an outline's
    centroid."""
    if len(outlines) != len(centres_nm):
        return False
    if not outlines:
        return True
    distance, _ = cKDTree([polygon_centroid(o) for o in outlines]).query(centres_nm)
    return bool((distance < 1.0).all())


@dataclass
class TileContours:
    """Every contact's contour from the detection and after edge refinement, for the contour layers (D113). Contact k
    lies in tile tile[k]; its contour is rows start[k]:start[k + 1] of `detected` and of `refined` (the same number of
    points: refinement moves each detected point along its normal), tile-local nm, closed (its first point again) and
    followed by a NaN row, so that all of them can be drawn as one line with connect="finite"."""
    tile: np.ndarray              # (n,) tile of each contact
    start: np.ndarray             # (n + 1,) its first row in detected / refined
    detected: np.ndarray          # (rows, 2) float32, tile-local nm
    refined: np.ndarray           # (rows, 2) float32
    detected_centres: np.ndarray  # (n, 2) tile-local nm, from the detection
    refined_centres: np.ndarray   # (n, 2): after refinement, the centres the run used (with refinement none: the
                                  # detected ones)
    # pattern contours compared with the design (D207): every clip's outlines (drawn shapes and their holes), tile-local
    # nm, closed and NaN-separated as detected, and the tile of each row; None: no clip read
    design: np.ndarray | None = None
    design_tile: np.ndarray | None = None


def _tile_any_contours(image_path, fov_nm, options: dict,
                       design: tuple | None = None) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """One image's contours of any pattern reduced to what TileContours needs, tile-local nm: (detected contours,
    refined contours, which are closed); at module level so that worker processes can run it. design: as _edge_tile
    (D199)."""
    image = load_sem_image(image_path)
    pixel_nm = fov_nm[0] / image.shape[1]
    detected, refined = find_contours(image, **options, **design_options(design, image.shape, pixel_nm))

    def local(points):
        return pixel_to_tile_nm(points, image.shape, pixel_nm)
    return [local(c) for c in detected.points], [local(c) for c in refined.points], detected.closed


def read_any_contours(result: ReleaseResult, progress, pool: ProcessPoolExecutor | None = None,
                      log=lambda text: None) -> "TileContours":
    """Reload general contours (D156) or closed horizontal L/S contours (D170). General contours use mean
    points to tell which are in view. Horizontal L/S uses the measured area centroids."""
    s = result.settings
    tiles, detected, refined, closed = [], [], [], []
    workers = contour_workers(result.image_paths, s.upscale, log, pool=pool)
    worker = horizontal_ls.tile_outlines if result.horizontal_ls else _tile_any_contours
    options = s if result.horizontal_ls else any_shape_options(s)
    arguments = ((path, tuple(size), options) for path, size in zip(result.image_paths, result.sizes))
    if result.horizontal_ls and result.analysis < 10:
        arguments = ((*args, True) for args in arguments)
    elif result.contour_clips:  # the inner side from the design, as the run kept it (D199)
        arguments = ((*args, (clip, (s.layer, s.datatype), s.design_search_nm))
                     for args, clip in zip(arguments, result.contour_clips))
    with helper_pool(workers) if pool is None else nullcontext(pool) as pool:
        with closing(bounded_results(pool, worker, arguments, workers)) as results:
            for k, (found, moved, whole) in enumerate(results):
                tiles.append(np.full(len(found), k))
                detected += found
                refined += moved
                closed += list(whole)
                progress((k + 1) / len(result.image_paths), f"Contours of tile {k + 1} of {len(result.image_paths)}")
    start = np.concatenate([[0], np.cumsum([len(c) + 2 for c in detected])]).astype(np.int64)
    centres = [np.array([polygon_centroid(c) if result.horizontal_ls else np.nanmean(c, axis=0)
                         for c in found]).reshape(-1, 2) for found in (detected, refined)]
    if result.horizontal_ls:
        start_tile = np.cumsum([0] + [len(t) for t in tiles])
        for k, expected in enumerate(result.sem_points):
            measured = centres[1][start_tile[k]:start_tile[k + 1]] + result.centers[k]
            if measured.shape != expected.shape or not np.allclose(measured, expected, atol=0.01, rtol=0):
                log(f"!! The L/S contours of {result.tile_ids[k]} differ from the centres of the run")
    found = TileContours(np.concatenate(tiles) if tiles else np.empty(0, int), start,
                         drawable_outlines(detected, closed), drawable_outlines(refined, closed), *centres)
    if not result.horizontal_ls and any(result.oas_paths):  # compared with the design (D207)
        found.design, found.design_tile = clip_outlines(result)
    return found


def clip_outlines(result: ReleaseResult) -> tuple[np.ndarray, np.ndarray]:
    """Every image's .oas clip as outlines to draw (D207): its drawn shapes and their holes (io.design.drawn_shapes),
    tile-local nm, as drawable_outlines gives them, and the tile of each row."""
    rows, tiles = [], []
    for k, path in enumerate(result.oas_paths):
        if path and Path(path).is_file():
            rings = [ring for shape in drawn_shapes(load_layout(path), result.settings.layer, result.settings.datatype)
                     for ring in shape]
            drawn = drawable_outlines(rings)
            rows.append(drawn)
            tiles.append(np.full(len(drawn), k))
    return (np.concatenate(rows) if rows else np.empty((0, 2), np.float32),
            np.concatenate(tiles) if tiles else np.empty(0, int))


def tile_contours(tile: TileResult) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """A tile reduced to what TileContours needs, tile-local nm: (detected contours, refined contours, detected
    centres, refined centres); a tile read from the store too (its outlines are read from its file here)."""
    def local(points):
        return pixel_to_tile_nm(np.asarray(points, dtype=float).reshape(-1, 2), tile.shape, tile.pixel_size_nm)
    return ([local(c) for c in tile.otsu.contours], [local(c) for c in tile.refined.contours],
            local(tile.otsu.centers), local(tile.refined.centers))


def _tile_contours(arguments: tuple, options: dict) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """process_tile(*arguments, **options) reduced to what TileContours needs (tile_contours); at module level so that
    worker processes can run it."""
    return tile_contours(process_tile(*arguments, **options))


def read_contours(result: ReleaseResult, progress: Callable[[float, str], None] = lambda fraction, stage: None,
                  log: Callable[[str], None] = lambda text: None,
                  pool: ProcessPoolExecutor | None = None, store=None) -> TileContours:
    """The contours of an image run (TileContours), found again as the run found them: each SEM image detected and
    refined with the run's settings (process_tile without its design), in worker processes like the tiles. The
    centres it used (the refined ones; the detected ones with refinement none; with the run's in-image map removed,
    if it had one) must be the run's; tiles where they are not (an image changed since the run?) are logged with !!.
    The contours and centres returned are the detection's, without the map: they lie on the image.
    pool: the worker processes to use, left running (high-performance mode, D151); None: new ones. If progress raises
    (MaskReg's Cancel, D152), the tiles not started are dropped. store (release.store.Store, D193): a tile stored with
    the key of what the run sent it (load_image_tiles) gives its outlines from there instead of being detected again
    (a realigned run's tiles never do: their centres moved)."""
    s = result.settings
    if s.pattern == "contours" or result.horizontal_ls:
        return read_any_contours(result, progress, pool, log)
    layer = (s.layer, s.datatype)
    sent = [(path, oas or None, center, size, layer)  # what the run sent each tile, whose key finds it in the store
            for path, oas, center, size in zip(result.image_paths, result.oas_paths, result.centers, result.sizes)]
    stored = {}
    for k, a in enumerate(sent if store is not None else []):
        tile, _ = store.entry("contacts", a[:2], (a[2:], tile_options(s))).tile(a)  # unreadable: detected again
        if tile is not None:
            stored[k] = tile
    if stored:
        log(f"Contours of {len(stored)} of {len(sent)} tiles read from the store, the others detected again")
    arguments = [(path, None, center, size, layer) for path, _, center, size, _ in sent]  # detected without the design
    tiles, detected, refined, detected_centres, refined_centres, differ = [], [], [], [], [], []
    with helper_pool() if pool is None else nullcontext(pool) as pool:  # a pool given is left running
        futures = {k: pool.submit(_tile_contours, a, contour_options(s)) for k, a in enumerate(arguments)
                   if k not in stored}
        try:
            for k in range(len(arguments)):
                found, moved, found_centres, moved_centres = (tile_contours(stored.pop(k)) if k in stored
                                                              else futures[k].result())
                used = moved_centres + result.centers[k]
                if result.intrafield is not None:  # the run stitched its centres with the map removed (D141)
                    used = correct_points(used, result.centers[k], result.intrafield)
                if used.shape != result.sem_points[k].shape or not np.allclose(used, result.sem_points[k], atol=0.01):
                    differ.append(result.tile_ids[k])
                tiles.append(np.full(len(found), k))
                detected += found
                refined += moved
                detected_centres.append(found_centres)
                refined_centres.append(moved_centres)
                progress((k + 1) / len(arguments), f"Contours of tile {k + 1} of {len(arguments)}")
        finally:
            for future in futures.values():
                future.cancel()  # after an error or a cancel (MaskReg, D152), the tiles not started are not read
    if differ:
        log(f"!! The contours of {len(differ)} tile(s) do not give the centres of the run (an image changed since the "
            f"run?): {differ}")
    start = np.concatenate([[0], np.cumsum([len(c) + 2 for c in detected])]).astype(np.int64)
    return TileContours(np.concatenate(tiles) if tiles else np.empty(0, int), start, drawable_outlines(detected),
                        drawable_outlines(refined), np.concatenate(detected_centres).reshape(-1, 2),
                        np.concatenate(refined_centres).reshape(-1, 2))


def drawable_outlines(contours: list[np.ndarray], closed: list | None = None) -> np.ndarray:
    """The contours (each (M, 2)) as one (rows, 2) float32 line to draw with connect="finite": each closed (its first
    point again) and followed by a NaN row. closed: per contour, False for an open one (D155), which gets a second
    NaN row instead of its first point, so that every contour takes its points + 2 rows."""
    nan = np.full((1, 2), np.nan)
    closed = [True] * len(contours) if closed is None else closed
    return np.concatenate([np.vstack([c, c[:1] if whole else nan, nan]) for c, whole in zip(contours, closed)]
                          ).astype(np.float32) if contours else np.empty((0, 2), np.float32)


def display_images(paths: list[str]):
    """The SEM images for display, one after the other in the order of paths, read a few at a time: per tile (image,
    shape of the full image). Downsampled by a whole factor if all of them at full size would exceed IMAGE_BUDGET_PX
    (judged from the first image). A generator closed early reads only the images in hand to their end."""
    factor = max(1, int(np.ceil(np.sqrt(load_sem_image(paths[0]).size * len(paths) / IMAGE_BUDGET_PX))))

    def read(path) -> tuple[np.ndarray, tuple[int, int]]:
        image = load_sem_image(path)
        small = image if factor == 1 else cv2.resize(image, (image.shape[1] // factor, image.shape[0] // factor),
                                                     interpolation=cv2.INTER_AREA)
        return small, image.shape
    with ThreadPoolExecutor(IMAGE_READERS) as pool:
        yield from pool.map(read, paths)


def read_display_images(paths: list[str], progress: Callable[[float, str], None] = lambda fraction, stage: None
                        ) -> list[tuple[np.ndarray, tuple[int, int]]]:
    """All of display_images, with progress."""
    images = []
    with closing(display_images(paths)) as reading:
        for image in reading:
            images.append(image)
            progress(len(images) / len(paths), f"Loading SEM image {len(images)} of {len(paths)}")
    return images
