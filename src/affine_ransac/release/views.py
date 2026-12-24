"""The release's tabs (docs/SPEC.md D77), pyqtgraph, presentation style (style.py).

StitchingView: tile outlines, overlaps used, design and measured (SEM) centres, at the nominal or the stitched
placement, or stitched + affine (D142: the measured side, images, centres and contours, also corrected by each tile's
moving-window affine, as the registration errors), under a status line that grades the stitching (stitching_verdict,
D109); the SEM–design pairs (a line from each contact's design centre to its measured centre, red where longer than
half the contact spacing: paired with a neighbouring design contact); on request (off at start, D76)
the overlaps not matched (filled in the colour of their stitching, D107), the tiles not stitched (thick red outline)
and the tile names (D108); the SEM images on request (Load SEM images: the app reads them in the background and calls
set_images), with an opacity slider; the design pattern on request (Load design: the .oas contacts filled, one colour
per stripe, set_design), so that the files of neighbouring stripes can be told apart where they overlap; the contours
and centres from the detection and after edge refinement on request (Load contours, set_contours, D113). A click
selects a tile (which image is this?) or a box of an overlap not matched (why?), drawn on top and explained beside
the plot (draw_selection, D112). Of a failed run (release.analysis.AnalysisFailed) also the tiles not measured, with
the count per reason; the cursor line names the tiles under the cursor and why each was not measured. Method (D195):
the run's stitching method; another one restarts the analysis from the stitching (the app's), not where the pattern
fixes the stitching (horizontal L/S, contours). Align by hand... and Pins... (D196): the app's windows to align the
selected image by hand and to list and remove the pins; the images aligned by hand are named in the status line and
in their details.

RegistrationView: the error after the run's calibration (the moving-window affine, or one RANSAC affine for the whole
run, D195; Calibration: the other one is redone by the app), measured (SEM) − design, in one figure: an arrow map
(arrows coloured by their length dr, jet, own colour bar) and colour maps of dx and dy (jet, shared colour scale,
rasterized to the screen like the research view; draw_map), side by side, or one above the other each across the
figure (View > Maps one above the other, the user's switch, D197; set_stacked), and showing the same area; values of
every contact (Auto: disks of 0.8 x the pitch, or a symbol size in pixels, D121), or their mean per cell of a square grid
(grid_means); grid lines (on at start); the profiles' line width (D121). Every map has its profiles beside it
(MarginalMap): the mean per row on its right, rotated so that y runs down the side like the map's y, and the mean
per column below it (hidden unless ticked, D118), of dr beside the arrows and of its own component beside dx and dy;
both follow the map's zoom and pan; in grid average, per row and column of cells (band_means, D125). At start and on
View All the maps show the contacts' full height, centred on them, at the maps' own width (fit, D117); one above the
other, the whole field. Each mean per row: Auto, or a range typed in the boxes just below it (D119); under them its
range (max − min) over all rows, of its largest ramp and between two lines dragged by hand, each drawn on the graph
when ticked (RangeLines, D127). Every mean per row and per column opens its frequency analysis in a window of its own
(SpectrumButton, D173). Mean per row over at least (D219): the points of the means per row averaged over fewer
contacts are left out of them; the maps and the means per column keep every contact.
Stripes (StripeSelector): the maps and profiles show the contacts of the stripes ticked; Areas (the same drop-down,
none ticked at start; D190, D228): of those, only the contacts in the areas ticked, their errors after the run's kind
of affine fitted on each area's contacts alone (release.analysis.calibrated_areas, by the app in the background). The
user draws the areas in the Areas window (areas_dialog.py, opened by the app). Copy profiles / Export
profiles CSV give both profiles as a table; Copy / Save image the whole figure, the graphs of dx and dy together
(D116) or one graph (also in each graph's right-click menu and its Copy button, D120).
SEM images behind the maps (SEMBackdrop, D198; also in the Contact size and L/S CD tabs): off at start, enabled once
loaded (Load SEM images here or in another tab), each image where the Stitching tab's Stitched + affine puts it, so
each contact's image lies under its dot; while shown, the colour maps are transparent between the contacts and as
opaque as Map opacity says.

ContactSizeTab (hidden unless turned on, D95): ROI width and Run measurement (the app measures in the background),
then ContactSizeView: maps of the area, xCD and yCD of every contact (any of them side by side, or one above the other,
D197, showing the same area),
the SEM value or SEM − design, each with its own jet colour bar from the 1st to the 99th percentile and, as the L/S CD
map, its mean per row on its right and, as in the Registration tab, its mean per column below it, hidden unless ticked
(MarginalMap, D188, D189). Of a horizontal
L/S run, titled L/S CD (D182): LineSpaceCDView, the CD map of its lines and spaces, both or one of them, with the
edge at the region's own outline, the white band's middle or its space side (D183), measured with the run (no ROI
width, no Run measurement); its mean per row on its right (MarginalMap, no mean per column), the lines and the
spaces each a line of its own (D184).

Everything is drawn relative to an origin in whole µm (OpenGL works in float32); the axes show mask µm.
"""

import csv
import html
import io
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from scipy.spatial import cKDTree

from affine_ransac.analysis import BY_IMAGE, CALIBRATIONS, CHOICES, RANSAC_AFFINE, ContactSizes, better_text
from affine_ransac.geometry.affine import apply_affine, recentre
from affine_ransac.overlap import points_in_box
from affine_ransac.pipeline import (PAIRING_GATE, PairResult, RejectedPair, StitchResult, contact_spacing,
                                    contact_stripes, pair_kind, stripe_boxes)
from affine_ransac.registration import band_means, error_summary, grid_means, largest_ramp, noise_sigma, row_means
from affine_ransac.release import horizontal_ls, style
from affine_ransac.fitting.moving_window import corrected, error_vectors
from affine_ransac.release.analysis import (ReleaseResult, area_tile_affines, calibrated_areas, mean_errors,
                                           pin_sources_in, pins_not_for, ransac_text, stitching_points, tile_affines)
from affine_ransac.release.areas import Area, in_areas
from affine_ransac.release.pins import offset_text
from affine_ransac.release.spectrum_window import MIN_POINTS, SpectrumWindow
from affine_ransac.stitching import placement_corrections
from affine_ransac.view_contact_size import QUANTITIES, size_summary, value_levels
from affine_ransac.view_points import box_outlines, tile_rectangles
from affine_ransac.view_registration import JET, colorize, draw_map

PLACEMENTS = {"stitched": "Stitched", "nominal": "Nominal", "corrected": "Stitched + affine"}  # D142: the last
PLACEMENT_TIP = ("Stitched: every tile moved by its stitching. Stitched + affine: the measured side (SEM images, "
                 "centres, contours) also corrected by the run's affine (moving window or RANSAC), as the registration "
                 "errors are; the design stays stitched. Nominal: as measured, at the stage positions")
CALIBRATION_LABELS = {"moving window": "Moving window", RANSAC_AFFINE: "RANSAC affine"}  # the Calibration chooser
LAYER_TIPS = {  # the Stitching tab's check boxes
    "Overlaps not matched": "Overlaps where both images (orange) or both .oas files (blue) have at least min_matched "
                            "contacts, but fewer of them pair up: left out of the stitching. Click one to see why",
    "Tiles not stitched": "Tiles that no used overlap links to the others: they have no position and are not measured",
    "SEM–design pairs": "A line from every contact's design centre to its measured centre at the placement shown: in "
                        "Stitched + affine its registration error, as the arrows, at true length. Red: longer than half "
                        "the contact spacing, so the measured contact was paired with a neighbouring design contact",
}
HINT = "Click a tile to see which image it is. With Overlaps not matched shown, click a box to see why it was not matched."
ALIGN_TIP = ("Move the selected image by hand onto its neighbours, e.g. a whole pitch the stitching got wrong; the "
             "analysis restarts from the stitching, starting it from there")
PINS_TIP = "The images aligned by hand: where each starts the stitching and which images it covers; remove them"
CONTOURS = ("Detected contours", "Refined contours", "Detected centres", "Refined centres")  # layers on request
PLACED_DESIGN = "Design outlines"  # pattern contours compared with the design (D207): each clip where it was placed
PLACED_DESIGN_TIP = ("Each image's .oas clip, outlined. Stitched: where the run placed it on the image's contours (the "
                     "stitched design moved by the image's offset from it); Nominal: at the image's stage position")
MAX_CONTOURS = 5000  # contacts in view whose contours are drawn; more are too small to read and slow to draw


def mask_plot(origin_nm: np.ndarray, title: str = "", data_unit_nm: float = 1.0,
              view_box: pg.ViewBox | None = None) -> pg.PlotItem:
    """A plot of data relative to origin_nm (data_unit_nm: see MaskAxis), axes in mask µm, equal x and y scales."""
    plot = pg.PlotItem(viewBox=view_box, axisItems={"bottom": style.MaskAxis("bottom", origin_nm[0], data_unit_nm),
                                                    "left": style.MaskAxis("left", origin_nm[1], data_unit_nm)})
    plot.setAspectLocked(True)
    style.style_plot(plot, title, "x (µm)", "y (µm)", grid=False)
    return plot


def figure(use_opengl: bool) -> pg.GraphicsLayoutWidget:
    widget = pg.GraphicsLayoutWidget()
    if use_opengl:
        widget.useOpenGL(True)
    widget.setBackground("w")
    return widget


def design_item(mask: np.ndarray, center_nm, fov_x_nm: float, color: str) -> pg.ImageItem:
    """A tile's design pattern (read_design_images mask, 1 = contact) in a colour, half transparent, nothing
    between the contacts; above the SEM images."""
    item = tile_image_item(mask, center_nm, fov_x_nm, mask.shape)
    rgb = QtGui.QColor(color)
    item.setLookupTable(np.array([[0, 0, 0, 0], [rgb.red(), rgb.green(), rgb.blue(), 170]], np.uint8))
    item.setLevels((0, 1))
    item.setZValue(-5)
    return item


def rectangles_item(boxes, pen, brush, name: str | None = None) -> pg.BarGraphItem:
    """Boxes (x0, x1, y0, y1) as one item that QPainter draws, also on an OpenGL viewport: there pyqtgraph draws plot
    lines itself, in their colour and width only, so dashed lines came out solid (D107)."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return pg.BarGraphItem(x0=b[:, 0], y0=b[:, 2], width=b[:, 1] - b[:, 0], height=b[:, 3] - b[:, 2], pen=pen,
                           brush=brush, name=name)


def overlaps_of(stitch: StitchResult, tile: int) -> dict:
    """The tile's overlaps in a stitching: neighbour -> its PairResult (used) or RejectedPair (not matched, skipped)."""
    return {o.j if o.i == tile else o.i: o for o in stitch.pairs + stitch.rejected if tile in (o.i, o.j)}


def direction(step) -> str:
    """Where a neighbour lies, from the offset (x, y) of its centre: above, below, left, right, or a corner."""
    dx, dy = step
    if abs(dy) > 2 * abs(dx):
        return "above" if dy > 0 else "below"
    side = "right" if dx > 0 else "left"
    return side if abs(dx) > 2 * abs(dy) else f"{'upper' if dy > 0 else 'lower'} {side}"


STITCHINGS = (  # name, the result's stitching and the points it was given (the SEM's moved by any pins, D196), the
    # gate that pairs contacts, plot symbol, text marks
    ("Measured", lambda r: r.stitch, stitching_points, "max_match_nm", "o", "●○"),
    ("Design", lambda r: r.design_stitch, lambda r: r.design_points, "design_max_match_nm", "s", "■□"))


def not_matched_in(r: ReleaseResult, i: int, j: int) -> list[str]:
    """The stitchings ("Measured", "Design") in which the overlap of tiles i and j was not matched."""
    return [name for name, stitch, *_ in STITCHINGS
            if isinstance(e := overlaps_of(stitch(r), i).get(j), RejectedPair) and e.failed]


def escaped(text) -> str:
    """Text of a run (a tile's or area's name, a log line, a setting) for use in HTML: shown as it is written, never read
    as formatting, which could load a file or address it names (D227)."""
    return html.escape(str(text), quote=False)


def pin_line(r: ReleaseResult, tile: int) -> list[str]:
    """A tile aligned by hand (D196), in words (HTML): where its pin started its stitching, and whose pin it is if another
    image's (the rest of its stripe); [] for a tile no pin covers."""
    source = pin_sources_in(r)[tile]
    if source < 0:
        return []
    pin = r.pins[source]
    whose = "" if pin.image == Path(r.image_paths[tile]).name else \
        f", by the pin of {escaped(pin.image)} (the rest of its stripe)"
    return [f"aligned by hand: {offset_text(pin.offset_nm)}{whose}"]


def pins_text(r: ReleaseResult) -> str:
    """The pins of a run in words (D196), for the Stitching tab's status line: ' 2 images aligned by hand.', and how
    many pins are kept but not applied in this run; '' without pins."""
    source = pin_sources_in(r)
    applied, text = int((source >= 0).sum()), ""
    if applied:
        text += f" {applied} image{'' if applied == 1 else 's'} aligned by hand."
    kept = len(r.pins) - len(set(source[source >= 0].tolist()))
    if kept:
        text += f" {kept} pin{'' if kept == 1 else 's'} kept, not applied in this run."
    return text


def tile_details(r: ReleaseResult, tile: int, not_measured: dict | None = None) -> str:
    """A tile in words (HTML, D112): name, stripe, centre and the shift each stitching gave it, and if aligned by hand
    where its pin started it (D196); then its overlaps not matched (in which stitching, with a link overlap:i:j to show
    why), and the neighbours of the others."""
    def shift(corrections):
        c = corrections[tile]
        return f"<span style='color:{style.FAILURE}'><b>not stitched</b></span> (no position, not measured)" \
            if np.isnan(c).any() else f"({c[0]:+.1f}, {c[1]:+.1f}) nm"

    def where(k):
        return f"{escaped(r.tile_ids[k])} ({direction(r.centers[k] - r.centers[tile])})"
    x, y = r.centers[tile] / 1000
    lines = [f"<span style='font-size:13pt'><b>{escaped(r.tile_ids[tile])}</b></span>",
             f"stripe {int(r.stripe[tile]) + 1}, centre ({x:.3f}, {y:.3f}) µm",
             f"Shift from the stitching: measured {shift(r.stitch.corrections)}, design "
             f"{shift(r.design_stitch.corrections)}"] + pin_line(r, tile)
    if r.settings.pattern == "contours":  # stitched by contours (D156): no overlaps of paired contacts to tell of
        return "<br>".join(lines[:2] + [f"Shift from the stitching by contours: {shift(r.stitch.corrections)}"])
    if not_measured and tile in not_measured:
        lines.append(f"<span style='color:{style.FAILURE}'><b>Not measured</b></span>: {escaped(not_measured[tile])}")
    overlaps = [overlaps_of(r.stitch, tile), overlaps_of(r.design_stitch, tile)]
    neighbours = sorted(set(overlaps[0]) | set(overlaps[1]), key=lambda k: r.tile_ids[k])
    failed = [(k, not_matched_in(r, tile, k)) for k in neighbours if not_matched_in(r, tile, k)]
    used = [k for k in neighbours if k not in dict(failed)
            and any(isinstance(found.get(k), PairResult) for found in overlaps)]
    skipped = [k for k in neighbours if k not in dict(failed) and k not in used]
    lines.append(f"<br><b>Overlaps with {len(neighbours)} images</b>")
    if failed:
        lines.append(f"<span style='color:{style.CAUTION}'><b>Not matched</b></span>, so not used to stitch; this image "
                     f"is placed through its other overlaps:")
        lines += [f"&nbsp;• {where(k)}, {' and '.join(names).lower()}: <a href='overlap:{tile}:{k}'>show why</a>"
                  for k, names in failed]
    else:
        lines.append(f"<span style='color:{style.OK}'>Nothing wrong:</span> every overlap with enough contacts "
                     f"was matched.")
    if used:
        lines.append("Used: " + ", ".join(where(k) for k in used))
    if skipped:
        lines.append("Skipped, too few contacts (fewer than min_matched): " + ", ".join(where(k) for k in skipped))
    return "<br>".join(lines)


def overlap_centres(r: ReleaseResult, points: np.ndarray, box, tile: int) -> np.ndarray:
    """Show horizontal L/S centres at their sampled x, including a slice cut by the overlap edge."""
    if r.horizontal_ls:
        x0, x1, y0, y1 = box
        pts = points[(points[:, 1] >= y0) & (points[:, 1] <= y1)]
        if r.analysis < 10:  # saved full-width contours
            return np.column_stack((np.full(len(pts), (x0 + x1) / 2), pts[:, 1]))
        cuts = horizontal_ls.slice_edges(r.centers[tile, 0], r.sizes[tile, 0])
        rows = np.searchsorted(cuts[1:-1], pts[:, 0])
        return pts[(cuts[rows] < x1) & (cuts[rows + 1] > x0)]
    return points[points_in_box(points, box)]


def overlap_details(r: ReleaseResult, i: int, j: int) -> str:
    """One overlap in words (HTML, D112): what each stitching made of it (not matched: pairs found and needed, each
    image's contacts in it), how to read the contacts drawn, links back to both tiles (tile:k)."""
    a, b, min_matched = (escaped(text) for text in (r.tile_ids[i], r.tile_ids[j], r.settings.min_matched))
    corner = pair_kind(r.centers, i, j) == "corner"
    lines = [f"<span style='font-size:13pt'><b>Overlap {a} – {b}</b></span>",
             f"{b} lies {direction(r.centers[j] - r.centers[i])} of {a}"
             + (": a corner overlap, a small area with few contacts." if corner else ".")]
    for name, stitch, points, gate, _, marks in STITCHINGS:
        e = overlaps_of(stitch(r), i).get(j)
        what = "images" if name == "Measured" else ".oas files"
        if isinstance(e, PairResult):
            lines.append(f"<br><b>{name}</b>: used, {len(e.ia)} pairs.")
        elif e is not None and e.failed:
            count_a, count_b = (len(overlap_centres(r, points(r)[k], e.box, k)) for k in (i, j))
            if name == "Measured" and r.settings.stitch_method in BY_IMAGE:  # stitch_image_by_image (D139)
                why = (f"Where the placement image by image put the two images, {e.matched} of the {e.in_box} "
                       f"contacts both should see pair up; at least half of them and {min_matched} "
                       f"(min_matched) are needed. A pair is a contact in both {what}, the two within "
                       f"{PAIRING_GATE * contact_spacing(r.sem_points):.3g} nm (a quarter of the contact spacing).")
            else:
                why = (f"{e.matched} pair(s) found, {min_matched} needed (min_matched): a pair is a "
                       f"contact in both {what}, the two within {getattr(r.settings, gate):g} nm ({gate}).")
            lines.append(f"<br><b>{name}</b>: <span style='color:{style.CAUTION}'><b>not matched</b></span>. {why} "
                         f"{a} has {count_a} contact(s) in the overlap ({marks[0]}), {b} has {count_b} ({marks[1]}).")
        elif e is not None:
            lines.append(f"<br><b>{name}</b>: skipped, only {e.in_box} contact(s) in the overlap.")
    if not_matched_in(r, i, j):
        if r.horizontal_ls:
            lines.append("<br>The markers show the L/S centres whose slices reach the overlap." if r.analysis >= 10
                         else "<br>The markers show the L/S centre heights at the middle of the overlap.")
        else:
            lines.append(f"<br><b>On the plot</b>, each one's contacts in the overlap, where they were compared: filled for "
                         f"{a} (solid outline), hollow for {b} (dashed outline). Filled inside hollow: the contact is in "
                         f"both. Filled or hollow alone: in one only; next to the other's edge this is normal, as each "
                         f"leaves out the contacts its own edge cuts.")
            pinned = [escaped(r.tile_ids[k]) for k in (i, j) if pin_sources_in(r)[k] >= 0]
            if pinned and "Measured" in not_matched_in(r, i, j):
                lines.append(f"{' and '.join(pinned)} aligned by hand: measured contacts drawn where the stitching "
                             f"started {'it' if len(pinned) == 1 else 'them'}.")
    lines.append(f"<br>Back to <a href='tile:{i}'>{a}</a> or <a href='tile:{j}'>{b}</a>")
    return "<br>".join(lines)


def name_label(text: str) -> pg.TextItem:
    """A tile's name, centred where it is placed: dark text on a white label, readable over SEM images (grey text on
    grey images was not, D108)."""
    return pg.TextItem(text, color=style.TEXT, anchor=(0.5, 0.5), fill=pg.mkBrush(255, 255, 255, 220),
                       border=pg.mkPen(style.MUTED))


def translucent(color: str, alpha: int = 70) -> QtGui.QBrush:
    """A fill of this colour that lets what is below show through (alpha of 255)."""
    fill = QtGui.QColor(color)
    fill.setAlpha(alpha)
    return QtGui.QBrush(fill)


def qtransform(matrix: np.ndarray) -> QtGui.QTransform:
    """A (3, 3) affine on column vectors (x, y, 1) as a QTransform."""
    return QtGui.QTransform(matrix[0, 0], matrix[1, 0], matrix[0, 1], matrix[1, 1], matrix[0, 2], matrix[1, 2])


def matrix_of(transform: QtGui.QTransform) -> np.ndarray:
    """A QTransform (affine) as a (3, 3) matrix on column vectors (x, y, 1)."""
    t = transform
    return np.array([[t.m11(), t.m21(), t.dx()], [t.m12(), t.m22(), t.dy()], [0.0, 0.0, 1.0]])


def tile_image_item(image: np.ndarray, center_nm, fov_x_nm: float, full_shape, fov_y_nm=None) -> pg.ImageItem:
    """A (possibly downsampled) SEM image covering its tile: pixel size = FOV / image width of the full image
    (full_shape, as the pipeline), image centre at center_nm, image rows downwards (y up on the plot)."""
    pixel_nm = fov_x_nm / full_shape[1]
    width, height = fov_x_nm, full_shape[0] * pixel_nm if fov_y_nm is None else fov_y_nm
    item = pg.ImageItem(image[::-1], axisOrder="row-major", levels=(0, 255))  # row 0 at the top
    item.setRect(QtCore.QRectF(center_nm[0] - width / 2, center_nm[1] - height / 2, width, height))
    item.setZValue(-10)
    return item


class StitchingView(QtWidgets.QWidget):
    def __init__(self, result: ReleaseResult, use_opengl: bool = True, on_load_images=None, on_load_design=None,
                 not_measured: dict[int, str] | None = None, on_load_contours=None, on_method=None, on_align=None,
                 on_pins=None):
        """on_load_images(): called by Load SEM images (None, or a result without images: button disabled);
        on_load_design(): the same for Load design (a result without .oas files: disabled); on_load_contours(): the
        same for Load contours (no images: disabled); not_measured: of a failed run, tile index -> why it was not
        measured (a layer Tiles not measured; None: no such layer); on_method(setting, value): called when another
        stitching method is chosen in Method (D195; stitch_method, or contour_stitching in a run of pattern contours,
        D220; the app restarts the analysis; None: no Method chooser);
        on_align(tile): called by Align by hand... with the image selected (D196; enabled with one image selected, no
        job running, in a run pins are for); on_pins(): called by Pins... (enabled when the run has pins, no job
        running); None: that button disabled."""
        super().__init__()
        self.result = result
        self.not_measured = not_measured
        self.on_align, self.on_pins, self.busy = on_align, on_pins, False
        self.contours = None  # TileContours, once loaded (set_contours)
        r = result
        # whole µm; a result without contacts (pattern contours, D156): from the tiles
        self.origin = np.round((np.concatenate(r.design_points) if sum(map(len, r.design_points)) else r.centers
                                ).mean(axis=0), -3)
        self.shifts = {"nominal": (np.zeros_like(r.centers), np.zeros_like(r.centers)),
                       "stitched": tuple(np.nan_to_num(c) for c in
                                         placement_corrections(r.stitch.corrections, r.design_stitch.corrections)["mean"])}
        self.shifts["corrected"] = self.shifts["stitched"]
        # Stitched + affine (D142): each tile's moving-window affine in plot data (about the origin); a failed run has
        # no moving window, so no such placement
        self.affines = None if r.moving is None else np.array([recentre(a, self.origin) for a in tile_affines(r)])
        self.image_items = []
        self.image_bases = []  # per SEM image, (3, 3) from its pixels to its nominal place, plot data (set_images)
        self.design_items = []  # (tile index, item)

        self.graphics = figure(use_opengl)
        self.plot = mask_plot(self.origin)
        self.graphics.addItem(self.plot)
        style.legend(self.plot)
        rectangles = [(x0 - self.origin[0], x1 - self.origin[0], y0 - self.origin[1], y1 - self.origin[1])
                      for x0, x1, y0, y1 in tile_rectangles(r.centers, r.sizes)]
        self.rectangles = rectangles
        self.layers = {}
        self.layers["Tile outlines"] = self._boxes(rectangles, pg.mkPen(style.TILES, width=1), "Tile outlines")
        self.layers["Overlaps used"] = self._boxes([self._local(p.box) for p in r.stitch.pairs],
                                                   pg.mkPen(style.OVERLAPS, width=1.5), "Overlaps used")
        self.layers["Design centres"] = self.plot.plot(pen=None, symbol="o", symbolSize=4, symbolPen=None,
                                                       symbolBrush=style.DESIGN, name="Design centres")
        used = "detected" if r.settings.refinement == "none" else "refined"  # the centres the run used
        self.layers["Measured centres"] = self.plot.plot(pen=None, symbol="o", symbolSize=3, symbolPen=None,
                                                         symbolBrush=style.SEM, name=f"Measured (SEM) centres, {used}")
        # D142: each contact's design centre joined to its measured centre (the error vector: the arrows' colour);
        # longer than half the contact spacing in red: paired with a neighbouring design contact
        self.long_pair_nm = contact_spacing(r.design_points) / 2
        self.layers["SEM–design pairs"] = [
            self.plot.plot(pen=pg.mkPen(style.DR, width=1), connect="pairs", name="SEM–design pairs"),
            self.plot.plot(pen=pg.mkPen(style.FAILURE, width=2.5), connect="pairs",
                           name=f"Pairs longer than half the contact spacing ({self.long_pair_nm:.0f} nm)")]
        # Failures: overlaps not matched filled in the colour of their stitching (measured or design), tiles not
        # stitched outlined thick in red, tiles not measured (a failed run) hatched in red.
        self.layers["Overlaps not matched"] = [
            self._rectangles([self._local(f.box) for f in stitch.rejected if f.failed], pg.mkPen(color, width=1),
                             translucent(color), f"{name} overlaps not matched")
            for name, stitch, color in (("Measured", r.stitch, style.SEM), ("Design", r.design_stitch, style.DESIGN))]
        unplaced = sorted(set(r.stitch.unplaced.tolist()) | set(r.design_stitch.unplaced.tolist()))
        self.layers["Tiles not stitched"] = self._rectangles(
            [rectangles[k] for k in unplaced], pg.mkPen(style.FAILURE, width=3), pg.mkBrush(None), "Tiles not stitched")
        if not_measured is not None:
            hatch = QtGui.QBrush(QtGui.QColor(style.FAILURE), QtCore.Qt.BrushStyle.BDiagPattern)
            self.layers["Tiles not measured"] = self._rectangles(
                [rectangles[k] for k in sorted(not_measured)], pg.mkPen(style.FAILURE, width=1), hatch,
                "Tiles not measured")
        self.names = []
        for name, center in zip(r.tile_ids, r.centers):
            text = name_label(name)
            text.setPos(*(center - self.origin))
            self.plot.addItem(text)
            self.names.append(text)
        self.layers["Tile names"] = self.names

        self.boxes = {}
        controls = QtWidgets.QHBoxLayout()  # the placement and the layers
        controls.addWidget(QtWidgets.QLabel("Placement:"))
        self.placement = QtWidgets.QComboBox()
        self.placement.addItems([label for key, label in PLACEMENTS.items() if key != "corrected"
                                 or self.affines is not None])
        self.placement.setToolTip(PLACEMENT_TIP)
        self.placement.currentIndexChanged.connect(lambda _: self.update_positions())
        controls.addWidget(self.placement)
        controls.addSpacing(16)
        hidden = {"Overlaps not matched", "Tiles not stitched", "Tiles not measured", "Tile names",
                  "SEM–design pairs"}  # off at start (D76)
        for name in self.layers:
            box = QtWidgets.QCheckBox(name)
            box.setToolTip(LAYER_TIPS.get(name, ""))
            box.setChecked(name not in hidden)
            box.toggled.connect(self.update_visibility)
            controls.addWidget(box)
            self.boxes[name] = box
        # The stitching method (D195): another one restarts the analysis from the stitching (on_method, the app's);
        # pattern contours has two ways of its own (D220)
        by_contours = r.kind == "images" and r.settings.pattern == "contours"
        self.method_setting = "contour_stitching" if by_contours else "stitch_method"
        self.method_label, self.method = QtWidgets.QLabel("Method:"), QtWidgets.QComboBox()
        self.method.addItems(CHOICES[self.method_setting])
        self.method_fixed = ("Horizontal L/S stitches the heights of its centres over all overlaps" if r.horizontal_ls
                             else None)  # the pattern fixes it
        self.method.setToolTip(self.method_fixed or f"How the images were stitched ({self.method_setting}). Choosing "
                               f"another restarts the analysis from the stitching: an image folder reads its images "
                               f"from the store")
        controls.addSpacing(16)
        controls.addWidget(self.method_label)
        controls.addWidget(self.method)
        if on_method is None:
            self.method_label.hide()
            self.method.hide()
        else:
            self.method.currentTextChanged.connect(
                lambda method: on_method(self.method_setting, method)
                if method != getattr(r.settings, self.method_setting) else None)
        controls.addStretch(1)
        loading = QtWidgets.QHBoxLayout()  # what is read on request: SEM images, design
        self.images_box = QtWidgets.QCheckBox("SEM images")
        self.images_box.setEnabled(False)
        self.images_box.toggled.connect(self.update_visibility)
        loading.addWidget(self.images_box)
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal, minimum=0, maximum=100, value=100)
        self.opacity.setFixedWidth(120)
        self.opacity.setEnabled(False)
        self.opacity.setToolTip("Opacity of the SEM images")
        self.opacity.valueChanged.connect(self.set_opacity)
        self.opacity_label = QtWidgets.QLabel("100 %")
        loading.addWidget(self.opacity)
        loading.addWidget(self.opacity_label)
        self.load_button = QtWidgets.QPushButton("Load SEM images")
        can_load = on_load_images is not None and bool(r.image_paths)
        self.load_button.setEnabled(can_load)
        self.load_button.setToolTip("Read the SEM images and show them under the centres" if can_load else
                                    "No SEM images: this folder holds contour CSVs" if not r.image_paths else
                                    "Not available")
        if can_load:
            self.load_button.clicked.connect(on_load_images)
        loading.addWidget(self.load_button)
        loading.addSpacing(16)
        self.design_box = QtWidgets.QCheckBox("Design pattern")
        self.design_box.setEnabled(False)
        self.design_box.setToolTip("The .oas contacts, one colour per stripe")
        self.design_box.toggled.connect(self.update_visibility)
        loading.addWidget(self.design_box)
        self.design_button = QtWidgets.QPushButton("Load design")
        can_load_design = on_load_design is not None and any(r.oas_paths)
        self.design_button.setEnabled(can_load_design)
        self.design_button.setToolTip("Read the .oas files and show their contacts, one colour per stripe"
                                      if can_load_design else "No .oas files")
        if can_load_design:
            self.design_button.clicked.connect(on_load_design)
        loading.addWidget(self.design_button)
        loading.addSpacing(16)
        placed_design = [PLACED_DESIGN] if len(r.design_offsets) else []  # contours compared with the design (D207)
        for name in list(CONTOURS) + placed_design:  # enabled once loaded (set_contours)
            box = QtWidgets.QCheckBox(name)
            box.setEnabled(False)
            box.toggled.connect(self.update_visibility)
            loading.addWidget(box)
            self.boxes[name] = box
        self.contours_button = QtWidgets.QPushButton("Load contours")
        can_load_contours = on_load_contours is not None and bool(r.image_paths)
        self.contours_button.setEnabled(can_load_contours)
        self.contours_button.setToolTip(
            "Detect and refine the contacts of every SEM image again, as the analysis did, and show both contours "
            "and centres" if can_load_contours else "No SEM images: this folder holds contour CSVs")
        if can_load_contours:
            self.contours_button.clicked.connect(on_load_contours)
        loading.addWidget(self.contours_button)
        self.contours_note = QtWidgets.QLabel("")
        self.contours_note.setStyleSheet(f"color: {style.MUTED}")
        loading.addWidget(self.contours_note)
        loading.addStretch(1)
        # Alignment by hand (D196): the app's windows; enabled by update_pin_buttons
        self.align_fixed = pins_not_for(r.kind, r.settings)  # why pins are not for this run ('' if they are)
        self.align_button = QtWidgets.QPushButton("Align by hand...")
        self.align_button.setToolTip(self.align_fixed or ALIGN_TIP)
        self.pins_button = QtWidgets.QPushButton("Pins...")
        self.pins_button.setToolTip(PINS_TIP)
        if on_align is not None:
            self.align_button.clicked.connect(lambda: on_align(self.selection[1]))
        if on_pins is not None:
            self.pins_button.clicked.connect(on_pins)
        loading.addWidget(self.align_button)
        loading.addWidget(self.pins_button)
        self.redraw_contours = QtCore.QTimer(self, singleShot=True, interval=50)  # after a zoom or pan
        self.redraw_contours.timeout.connect(self.update_contours)
        self.plot.vb.sigRangeChanged.connect(lambda *_: self.redraw_contours.start())

        self.status = QtWidgets.QLabel(self.status_text())
        self.status.setWordWrap(True)
        self.cursor_label = QtWidgets.QLabel(HINT)
        self.cursor_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)  # it names tiles (D227)
        self.cursor_label.setStyleSheet(f"color: {style.MUTED}")
        self.plot.scene().sigMouseMoved.connect(self._show_cursor)
        # What a click selected (D112): None, ("tile", k) or ("overlap", i, j); drawn on top, explained beside the plot.
        self.selection, self.selection_items, self.selection_legend = None, [], []
        self.details = QtWidgets.QTextBrowser()
        self.details.setFixedWidth(400)
        self.details.setOpenLinks(False)
        self.details.anchorClicked.connect(self._link)
        self.details.hide()
        self.plot.scene().sigMouseClicked.connect(self._clicked)

        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(style.figure_bar("Stitching", style.image_buttons(lambda: self.graphics, "stitching")))
        layout.addWidget(self.status)
        layout.addLayout(controls)
        layout.addLayout(loading)
        figure_row = QtWidgets.QHBoxLayout()
        figure_row.addWidget(self.graphics, stretch=1)
        figure_row.addWidget(self.details)
        layout.addLayout(figure_row, stretch=1)
        layout.addWidget(self.cursor_label)
        # The legend lists the layers shown only: with every layer listed it grew long, and its eye icons hid an item
        # without unticking its box.
        self.legend_entries = [(sample.item, label.text) for sample, label in self.plot.legend.items]
        self.update_positions()
        self.update_visibility()
        self.plot.autoRange()
        self.update_state(busy=False)

    def _local(self, box):
        x0, x1, y0, y1 = box
        return x0 - self.origin[0], x1 - self.origin[0], y0 - self.origin[1], y1 - self.origin[1]

    def _boxes(self, boxes, pen, name):
        x, y = box_outlines(boxes)
        return self.plot.plot(x, y, pen=pen, connect="finite", name=f"{name} ({len(boxes)})" if boxes else None)

    def _rectangles(self, boxes, pen, brush, name):
        """rectangles_item of the boxes, in the plot and in the legend with their count."""
        item = rectangles_item(boxes, pen, brush, f"{name} ({len(boxes)})")
        self.plot.addItem(item)
        return item

    def status_text(self) -> str:
        """What the stitching means for the results, worst first (D109), then the counts of both stitchings."""
        r, parts = self.result, []
        n = len(r.tile_ids)
        if r.settings.pattern == "contours":  # stitched by contours (D156): its findings from the log, !! in red
            found = [escaped(line) for text in r.log
                     if text.startswith(("Stitching by contours", "Overlaps after", "!!")) for line in text.split("\n")]
            return "<br>".join(f"<span style='color:{style.FAILURE}'><b>{line[3:]}</b></span>"
                               if line.startswith("!!") else line for line in found) +                 "<br><i>Load contours</i> and zoom into an overlap: the contours of both images should lie on each other."
        for name, stitch in (("Measured", r.stitch), ("Design", r.design_stitch)):
            failed = sum(f.failed for f in stitch.rejected)
            parts.append(f"{name}: {n - len(stitch.unplaced)} of {n} tiles stitched, {len(stitch.pairs)} overlaps used, "
                         f"{failed} not matched")
        method = "horizontal L/S centre heights, stage x fixed" if r.horizontal_ls else escaped(r.settings.stitch_method)
        text = "<br>".join(stitching_verdict(r)) + "<br>" + "; ".join(parts) + f". Method: {method}." + pins_text(r)
        ticks = [f"<i>{name}</i>" for name, shown in
                 (("Overlaps not matched", any(f.failed for f in r.stitch.rejected + r.design_stitch.rejected)),
                  ("Tiles not stitched", len(r.stitch.unplaced) or len(r.design_stitch.unplaced))) if shown]
        if ticks:
            text += f" Tick {' and '.join(ticks)} to see where" + \
                    ("; click a box to see why." if "<i>Overlaps not matched</i>" in ticks else ".")
        if self.not_measured is not None:
            reasons = Counter(self.not_measured.values()).most_common()
            text += f"<br><span style='color:{style.FAILURE}'><b>{len(self.not_measured)} of {n} tiles not " \
                    f"measured:</b></span> " + "; ".join(f"{escaped(reason)} ({count})" for reason, count in reasons) + \
                    ". Tick <i>Tiles not measured</i> to see where; the line below the plot names the tiles under " \
                    "the cursor."
        return text

    def mode(self) -> str:
        return list(PLACEMENTS)[self.placement.currentIndex()]

    def update_state(self, busy: bool):
        """The Method chooser (D195): disabled while a job runs and where the run's pattern fixes its stitching; between
        jobs it shows the run's method, so that a choice whose run was cancelled or failed goes back to it. And the
        buttons of the alignment by hand (update_pin_buttons)."""
        self.busy = busy
        self.method.setEnabled(not busy and self.method_fixed is None)
        if not busy:
            self.method.blockSignals(True)
            self.method.setCurrentText(getattr(self.result.settings, self.method_setting))
            self.method.blockSignals(False)
        self.update_pin_buttons()

    def update_pin_buttons(self):
        """Align by hand... (D196): only with one image selected (one click selects one thing), no job running, in a
        run pins are for (else its tooltip says why); Pins...: when the run has pins and no job is running."""
        one_image = self.selection is not None and self.selection[0] == "tile"
        self.align_button.setEnabled(self.on_align is not None and one_image and not self.busy and not self.align_fixed)
        self.pins_button.setEnabled(self.on_pins is not None and bool(self.result.pins) and not self.busy)

    def update_positions(self):
        """Put the centres, images, contours and SEM–design pairs at the chosen placement."""
        r = self.result
        sem_shift, design_shift = self.shifts[self.mode()]
        sem = np.concatenate([self._corrected(p + sem_shift[k] - self.origin, k) for k, p in enumerate(r.sem_points)])
        design = np.concatenate([p + design_shift[k] for k, p in enumerate(r.design_points)]) - self.origin
        self.layers["Measured centres"].setData(sem[:, 0], sem[:, 1])
        self.layers["Design centres"].setData(design[:, 0], design[:, 1])
        for k, (item, base) in enumerate(zip(self.image_items, self.image_bases)):
            moved = np.eye(3)
            moved[:2, 2] = sem_shift[k]
            if self.mode() == "corrected":
                moved = self.affines[k] @ moved
            item.setTransform(qtransform(moved @ base))
        for k, item in self.design_items:  # a realigned tile's design is not its own file: the files stay put
            item.setPos(*(design_shift[k] if not r.settings.realign else (0.0, 0.0)))
        if self.contours is not None:
            c = self.contours
            for name, centres in (("Detected centres", c.detected_centres), ("Refined centres", c.refined_centres)):
                xy = self._contour_points(centres, np.arange(len(centres)))
                self.layers[name].setData(xy[:, 0], xy[:, 1])
            self.update_contours()
        self.draw_pairs()
        self.draw_selection()  # images loaded since come to the front

    def _corrected(self, xy: np.ndarray, tiles) -> np.ndarray:
        """Measured points as plot data at the stitched (or nominal) placement, in Stitched + affine also moved by the
        moving-window affine of their tile (D142); tiles: the tile of every point, or one tile for all."""
        if self.mode() != "corrected":
            return xy
        a = self.affines[tiles]
        if a.ndim == 2:
            return apply_affine(a, xy)
        return np.einsum("nij,nj->ni", a[:, :2, :2], xy) + a[:, :2, 2]

    def draw_pairs(self):
        """The SEM–design pairs at the placement shown (D142): from each contact's design centre to its measured centre,
        stitched, or in Stitched + affine corrected as its registration error (design + the moving window's residual);
        none at the nominal placement, where a contact seen by several images has no one position. Longer than half
        the contact spacing: the red layer. Drawn as arrows (arrow_segments), so that pairs one pitch long, which meet
        end to end, can be told apart."""
        r, mode = self.result, self.mode()
        start = r.design_nm - self.origin
        if mode == "nominal":
            end = np.full_like(start, np.nan)
        else:
            delta = error_vectors(r.moving, r.across) if mode == "corrected" else r.sem_nm - r.design_nm
            if r.horizontal_ls:
                delta = np.column_stack((np.zeros(len(delta)), delta[:, 1]))
            end = start + delta
        length = np.linalg.norm(end - start, axis=1)
        shown = np.isfinite(length)
        long = shown & (length > self.long_pair_nm)
        for item, keep in zip(self.layers["SEM–design pairs"], (shown & ~long, long)):
            item.setData(*arrow_segments(start[keep], end[keep] - start[keep]), connect="pairs")

    def update_visibility(self, *_):
        for name, items in self.layers.items():
            for item in items if isinstance(items, list) else [items]:
                item.setVisible(self.boxes[name].isChecked())
        for item in self.image_items:
            item.setVisible(self.images_box.isChecked())
        for _, item in self.design_items:
            item.setVisible(self.design_box.isChecked())
        self.plot.legend.clear()
        for item, name in self.legend_entries + self.selection_legend:
            if item.isVisible():
                self.plot.legend.addItem(item, escaped(name))  # it shows HTML; tiles and settings are named in it
        for sample, _ in self.plot.legend.items:  # a click on an entry hides it: untick its layer to match
            sample.sigClicked.connect(self._legend_clicked)

    def _legend_clicked(self, item):
        """A click on a legend entry hid its item: untick its layer too, once the click is handled (unticking rebuilds
        the legend, the clicked entry with it)."""
        for name, items in self.layers.items():
            if any(item is other for other in (items if isinstance(items, list) else [items])):
                QtCore.QTimer.singleShot(0, lambda name=name: self.boxes[name].setChecked(False))

    def _clicked(self, event):
        """A left click on the plot (not on its legend) selects what is there (select_at)."""
        position = event.scenePos()
        if event.button() != QtCore.Qt.MouseButton.LeftButton or event.double() or \
                not self.plot.vb.sceneBoundingRect().contains(position) or \
                self.plot.legend.sceneBoundingRect().contains(position):
            return
        point = self.plot.vb.mapSceneToView(position)
        self.select_at(np.array([point.x(), point.y()]) + self.origin)

    def select_at(self, point_nm):
        """Select what a click at this point (mask nm) is on (D112): with Overlaps not matched shown, a not-matched
        overlap whose box holds it (the smallest, e.g. a corner inside a strip); else the tile whose box holds it (in
        an overlap, the one whose centre is nearer); else nothing."""
        r = self.result

        def holds(box):
            return box[0] <= point_nm[0] <= box[1] and box[2] <= point_nm[1] <= box[3]
        if self.boxes["Overlaps not matched"].isChecked():
            boxes = [f for f in r.stitch.rejected + r.design_stitch.rejected if f.failed and holds(f.box)]
            if boxes:
                f = min(boxes, key=lambda f: (f.box[1] - f.box[0]) * (f.box[3] - f.box[2]))
                return self.select(("overlap", f.i, f.j))
        inside = np.flatnonzero(np.all(np.abs(r.centers - point_nm) <= r.sizes / 2, axis=1))
        nearest = inside[np.argmin(np.linalg.norm(r.centers[inside] - point_nm, axis=1))] if len(inside) else None
        self.select(None if nearest is None else ("tile", int(nearest)))

    def _link(self, url: QtCore.QUrl):
        """A link in the details beside the plot: tile:k or overlap:i:j; an overlap is then shown whole."""
        kind, *numbers = url.toString().split(":")
        numbers = [int(n) for n in numbers]
        self.select((kind, *numbers))
        if kind == "overlap":
            i, j = numbers
            x0, x1, y0, y1 = self._local((overlaps_of(self.result.stitch, i).get(j)
                                          or overlaps_of(self.result.design_stitch, i)[j]).box)
            margin = 0.6 * max(x1 - x0, y1 - y0) + 100  # nm: a corner overlap is only a few hundred nm wide
            self.plot.vb.setRange(xRange=(x0 - margin, x1 + margin), yRange=(y0 - margin, y1 + margin), padding=0)

    def select(self, selection):
        """Select None, ("tile", k) or ("overlap", i, j) and draw it (draw_selection)."""
        self.selection = selection
        self.draw_selection()
        self.update_pin_buttons()

    def draw_selection(self):
        """Draw the selection on top and explain it beside the plot (D112).
        A tile: only its outline (black on white, seen on any image) and its name; its SEM image and design pattern
        come to the front, so that it is its own image that shows in its overlaps (tile_details).
        An overlap not matched: only its two tiles, the first outlined solid and the second dashed, both named; the
        overlap's box in the colour of each stitching that did not match it; and each tile's contacts in that box
        where they were compared (nominal placement, as the box), filled for the first and hollow for the second
        (circles measured, squares design), named in the legend (overlap_details)."""
        for item in self.selection_items:
            self.plot.removeItem(item)
        self.selection_items, self.selection_legend = [], []
        for item in self.image_items:
            item.setZValue(-10)
        for _, item in self.design_items:
            item.setZValue(-5)
        if self.selection is None:
            self.details.hide()
        elif self.selection[0] == "tile":
            self._draw_tile(self.selection[1])
        else:
            self._draw_overlap(*self.selection[1:])
        for item in self.selection_items:
            item.setZValue(50)
            self.plot.addItem(item)
        if hasattr(self, "legend_entries"):  # not while the view is being built
            self.update_visibility()

    def _outline(self, tile: int, dashed: bool = False):
        """A tile's outline, black on a white halo, and its name."""
        line = QtCore.Qt.PenStyle.DashLine if dashed else QtCore.Qt.PenStyle.SolidLine
        box = [self.rectangles[tile]]
        label = name_label(self.result.tile_ids[tile])
        label.setPos(*(self.result.centers[tile] - self.origin))
        self.selection_items += [rectangles_item(box, pg.mkPen("w", width=6), pg.mkBrush(None)),
                                 rectangles_item(box, pg.mkPen("k", width=3, style=line), pg.mkBrush(None)), label]

    def _draw_tile(self, tile: int):
        self._outline(tile)
        if self.image_items:
            self.image_items[tile].setZValue(-9)
        for k, item in self.design_items:
            if k == tile:
                item.setZValue(-4)
        self.details.setHtml(tile_details(self.result, tile, self.not_measured))
        self.details.show()

    def _draw_overlap(self, i: int, j: int):
        r = self.result
        self._outline(i)
        self._outline(j, dashed=True)
        for name, stitch, points, _, symbol, _ in STITCHINGS:
            entry = overlaps_of(stitch(r), i).get(j)
            if not (isinstance(entry, RejectedPair) and entry.failed):
                continue
            color = style.SEM if name == "Measured" else style.DESIGN
            self.selection_items.append(rectangles_item([self._local(entry.box)], pg.mkPen(color, width=2.5),
                                                        pg.mkBrush(None)))
            for k, filled in ((i, True), (j, False)):  # where they were compared: nominal, as the box
                xy = overlap_centres(r, points(r)[k], entry.box, k) - self.origin
                if filled:
                    marks = [pg.PlotDataItem(xy[:, 0], xy[:, 1], pen=None, symbol=symbol, symbolSize=9,
                                             symbolBrush="k", symbolPen=pg.mkPen("w", width=1.5))]
                else:  # a black ring on a white one
                    marks = [pg.PlotDataItem(xy[:, 0], xy[:, 1], pen=None, symbol=symbol, symbolSize=15,
                                             symbolBrush=pg.mkBrush(None), symbolPen=pg.mkPen(ring, width=width))
                             for ring, width in (("w", 4), ("k", 2))]
                self.selection_items += marks
                self.selection_legend.append((marks[-1], f"{r.tile_ids[k]}: {name.lower()} contacts in the overlap"))
        self.details.setHtml(overlap_details(r, i, j))
        self.details.show()

    def set_images(self, images: list[tuple[np.ndarray, tuple]], show: bool = True):
        """Show the SEM images: per tile (image, shape of the full image), from the app's loader; show False (loaded by
        another tab's Load SEM images, D198): the box enabled, not ticked."""
        for item in self.image_items:
            self.plot.removeItem(item)
        self.image_items = []
        self.image_bases = []
        for (image, full_shape), center, size in zip(images, self.result.centers, self.result.sizes):
            item = tile_image_item(image, center - self.origin, size[0], full_shape,
                                   size[1] if self.result.horizontal_ls else None)
            self.plot.addItem(item)
            self.image_items.append(item)
            self.image_bases.append(matrix_of(item.transform()))  # its pixels to its nominal place (update_positions)
        self.images_box.setEnabled(True)
        self.opacity.setEnabled(True)
        self.set_opacity(self.opacity.value())
        self.images_box.setChecked(show)
        self.load_button.setEnabled(False)
        self.update_positions()
        self.update_visibility()

    def set_design(self, masks: list[np.ndarray | None]):
        """Show the design pattern: per tile its mask (release.analysis.read_design_images; None: no .oas) at its
        file's position (result.oas_centers), in the colour of the tile's stripe."""
        for _, item in self.design_items:
            self.plot.removeItem(item)
        self.design_items = []
        r = self.result
        for k, mask in enumerate(masks):
            if mask is not None:
                color = style.STRIPES[int(r.stripe[k]) % len(style.STRIPES)]
                item = design_item(mask, r.oas_centers[k] - self.origin, r.sizes[k][0], color)
                self.plot.addItem(item)
                self.design_items.append((k, item))
        self.design_box.setEnabled(True)
        self.design_box.setChecked(True)
        self.design_button.setEnabled(False)
        self.update_positions()
        self.update_visibility()

    def set_contours(self, contours):
        """Show the contours and centres from the detection and after edge refinement (release.analysis
        read_contours, TileContours; D113) as four layers, ticked once loaded (with refinement none the two of the
        detection only, D124); they follow the placement."""
        r, self.contours = self.result, contours
        for name, color in zip(CONTOURS, (style.DETECTED, style.REFINED) * 2):
            if name in self.layers:
                self.plot.removeItem(self.layers[name])
                self.legend_entries = [(item, label) for item, label in self.legend_entries
                                       if item is not self.layers[name]]
            # the detection method and the edge rule (D122) the contours come from
            label = f"{name} ({r.settings.detection if name.startswith('Detected') else r.settings.refinement})"
            if name.endswith("contours"):
                item = pg.PlotDataItem(pen=pg.mkPen(color, width=1.5), connect="finite")
            else:
                item = pg.PlotDataItem(pen=None, symbol="+", symbolSize=9, symbolPen=pg.mkPen(color, width=1.5))
            self.plot.addItem(item)
            self.legend_entries.append((item, label))
            self.layers[name] = item
            # with refinement none the refined contours and centres are the detected ones: not offered (D124)
            offered = name.startswith("Detected") or r.settings.refinement != "none"
            if r.settings.pattern == "contours" and name.endswith("centres"):  # only contacts have a centre
                offered = False
            self.boxes[name].setEnabled(offered)
            self.boxes[name].setChecked(offered)
            self.boxes[name].setToolTip("" if offered or r.settings.pattern == "contours" else
                                        "Refinement none: the detected contours and centres are the measured ones")
        if PLACED_DESIGN in self.boxes and contours.design is not None:  # off at start
            if PLACED_DESIGN in self.layers:
                self.plot.removeItem(self.layers[PLACED_DESIGN])
                self.legend_entries = [(item, label) for item, label in self.legend_entries
                                       if item is not self.layers[PLACED_DESIGN]]
            item = pg.PlotDataItem(pen=pg.mkPen(style.DESIGN, width=1.5), connect="finite")
            self.plot.addItem(item)
            self.legend_entries.append((item, PLACED_DESIGN))
            self.layers[PLACED_DESIGN] = item
            self.boxes[PLACED_DESIGN].setEnabled(True)
            self.boxes[PLACED_DESIGN].setToolTip(PLACED_DESIGN_TIP)
        self.contours_button.setEnabled(False)
        self.update_positions()
        self.update_visibility()

    def _contour_points(self, xy: np.ndarray, contact: np.ndarray) -> np.ndarray:
        """Points of loaded contacts in tile-local nm (xy; contact: the loaded contact of each point) as plot data at
        the placement shown: their tile's centre and shift, in Stitched + affine also its affine (D142)."""
        tile = self.contours.tile[contact]
        return self._corrected(xy + self.result.centers[tile] + self.shifts[self.mode()][0][tile] - self.origin, tile)

    def update_contours(self):
        """Draw the contours of the contacts in view (with a margin), at the placement shown; none if more than
        MAX_CONTOURS are in view (too small to read, and slow to draw), and the note beside the button says to zoom
        in."""
        c = self.contours
        if c is None:
            return
        centres = self._contour_points(c.refined_centres, np.arange(len(c.refined_centres)))
        (x0, x1), (y0, y1) = self.plot.vb.viewRange()
        margin = 0.05 * max(x1 - x0, y1 - y0)
        if self.result.settings.pattern == "contours" or self.result.horizontal_ls:  # contours can span a tile
            tile_in_view = np.array([a < x1 and b > x0 and low < y1 and high > y0  # in view (D156)
                                     for a, b, low, high in self.rectangles])
            inside = np.flatnonzero(tile_in_view[c.tile])
        else:
            inside = np.flatnonzero((centres[:, 0] > x0 - margin) & (centres[:, 0] < x1 + margin)
                                    & (centres[:, 1] > y0 - margin) & (centres[:, 1] < y1 + margin))
        too_many = len(inside) > MAX_CONTOURS
        shown = self.boxes["Detected contours"].isChecked() or self.boxes["Refined contours"].isChecked()
        self.contours_note.setText("Zoom in to see the contours" if too_many and shown else "")
        if too_many:
            inside = inside[:0]
        lengths = c.start[inside + 1] - c.start[inside]
        rows = np.repeat(c.start[inside] - np.cumsum(lengths) + lengths, lengths) + np.arange(lengths.sum())
        contact = np.repeat(inside, lengths)
        for name, points in (("Detected contours", c.detected), ("Refined contours", c.refined)):
            xy = self._contour_points(points[rows], contact)  # the NaN rows between contours stay NaN
            self.layers[name].setData(xy[:, 0], xy[:, 1], connect="finite")
        if PLACED_DESIGN in self.layers:  # the clips of the tiles in view (D207)
            rows = np.flatnonzero(tile_in_view[c.design_tile]) if not too_many else np.empty(0, int)
            tile = c.design_tile[rows]
            moved = self.result.centers[tile] + self.shifts[self.mode()][1][tile]
            if self.mode() == "stitched":  # on the contours: moved by its offset (NaN: not placed, not drawn)
                moved = moved + self.result.design_offsets[tile]
            xy = c.design[rows] + moved - self.origin
            self.layers[PLACED_DESIGN].setData(xy[:, 0], xy[:, 1], connect="finite")

    def set_opacity(self, percent: int):
        """Opacity of the SEM images, 0 (transparent) to 100 %."""
        for item in self.image_items:
            item.setOpacity(percent / 100)
        self.opacity_label.setText(f"{percent} %")

    def _show_cursor(self, scene_pos):
        pos = self.plot.vb.mapSceneToView(scene_pos)
        point = np.array([pos.x(), pos.y()]) + self.origin
        tiles = self.tiles_at(point)
        self.cursor_label.setText(f"x = {point[0] / 1000:.4f} µm, y = {point[1] / 1000:.4f} µm (mask)"
                                  + (f"   Under the cursor: {tiles}" if tiles else ""))

    def tiles_at(self, point_nm) -> str:
        """The tiles whose (nominal) box holds the point, mask nm; of a failed run each with why it was not measured."""
        r, why = self.result, self.not_measured or {}
        inside = np.flatnonzero(np.all(np.abs(r.centers - point_nm) <= r.sizes / 2, axis=1))
        return ", ".join(r.tile_ids[k] + (f" (not measured: {why[k]})" if k in why else "") for k in inside)


def stitching_verdict(r: ReleaseResult) -> list[str]:
    """One coloured line per finding about the stitching, worst first (D109): an error (overlaps paired one contact row
    off: errors near them can be wrong by a pitch), a warning (tiles not stitched: not measured), or, if neither, OK,
    with a note when overlaps were not matched (left out; every tile still placed through its others)."""
    def line(color, headline, text):
        return f"<span style='color:{color}'><b>{headline}</b></span> {text}"
    names, n, lines = [escaped(name) for name in r.tile_ids], len(r.tile_ids), []
    if r.slipped:
        shown = ", ".join(f"{names[i]} / {names[j]}" for i, j in r.slipped[:3]) + (", ..." if len(r.slipped) > 3 else "")
    if r.slipped and r.settings.stitch_method in BY_IMAGE:
        lines.append(line(style.FAILURE, f"Error: {len(r.slipped)} overlap(s) do not line up.",
                          f"({shown}) Where the stitching placed their images, fewer than half of their contacts pair "
                          f"up, another shift of one image {better_text(r.settings)}, or the two images lie more than "
                          f"overlap_tolerance_nm apart, so the errors of the tiles around them can be wrong."))
    elif r.slipped:
        lines.append(line(style.FAILURE, f"Error: {len(r.slipped)} overlap(s) paired one contact row off?",
                          f"({shown}) Their measured shift is more than max_match_nm away from the one the images taken "
                          f"one after the other predict, so the errors of the tiles around them can be wrong by up to a "
                          f"pitch. The stitching method <i>measurement order first</i> avoids this."))
    unplaced = set(r.stitch.unplaced.tolist()) | set(r.design_stitch.unplaced.tolist())
    if unplaced:
        lines.append(line(style.FAILURE, f"Warning: {len(unplaced)} of {n} tiles not stitched.",
                          "They have no position, so their contacts are missing from the Registration tab (white "
                          "there); its numbers cover the other tiles only."))
    if not lines:
        failed = {name: [f for f in stitch.rejected if f.failed]
                  for name, stitch in (("measured", r.stitch), ("design", r.design_stitch))}
        if any(failed.values()):
            counts = " and ".join(f"{len(found)} {name}" for name, found in failed.items() if found)
            corners = sum(pair_kind(r.centers, f.i, f.j) == "corner" for found in failed.values() for f in found)
            total = sum(len(found) for found in failed.values())
            where = "" if not corners else " (all at corners," if corners == total else f" ({corners} at corners,"
            lines.append(line(style.CAUTION, "Stitching OK, with overlaps not matched.",
                              f"All {n} tiles are stitched, so all are measured. {counts} overlap(s) were not matched"
                              + (f"{where} where two images share only a few contacts)" if corners else "")
                              + " and are left out: their tiles are placed through their other overlaps."))
        else:
            lines.append(line(style.OK, "Stitching OK.", f"All {n} tiles stitched."))
    if r.slipped is None:
        lines.append("This run was saved before MaskReg kept the check for overlaps paired one row off: see its log.")
    return lines


def finite_percentile(values: np.ndarray, q: float) -> float:
    """The q-th percentile of the finite values (D217: a component not measured is NaN), 0 without any."""
    finite = values[np.isfinite(values)]
    return float(np.percentile(finite, q)) if len(finite) else 0.0


def value_counts(means, position: np.ndarray, values: np.ndarray, *args) -> np.ndarray:
    """(rows, k): per row of means (row_means, or band_means; args: their gap or width) how many contacts its mean of
    each value averages, those that have it (D217: a value not measured is NaN, left out of its mean). The mean of
    "has it" (1 or 0) times the row's contacts."""
    _, share, count = means(position, np.isfinite(values).astype(float), *args)
    return np.rint(share * count[:, None]).astype(int)


def summary_text(error_nm: np.ndarray) -> str:
    s = error_summary(error_nm)
    return (f"mean dx {s['mean_x_nm']:+.2f} nm, dy {s['mean_y_nm']:+.2f} nm; 3σ dx {s['3sigma_x_nm']:.2f} nm, "
            f"dy {s['3sigma_y_nm']:.2f} nm; max |error| {s['max_nm']:.2f} nm")


def nice_number(value: float) -> float:
    """The 1, 2 or 5 x 10^k nearest below value (value > 0)."""
    exponent = np.floor(np.log10(value))
    return max(m for m in (1, 2, 5) if m * 10 ** exponent <= value) * 10 ** exponent


def arrow_segments(start: np.ndarray, vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x, y of the line segments of arrows start -> start + vector: per arrow its shaft and two head strokes (30 %
    of its length, 25° off the shaft), for PlotCurveItem(connect="pairs")."""
    end = start + vector
    angle = np.arctan2(vector[:, 1], vector[:, 0])
    head = 0.3 * np.linalg.norm(vector, axis=1)
    strokes = [start, end]
    for turn in (np.pi - np.radians(25), np.pi + np.radians(25)):
        tip = end + head[:, None] * np.column_stack([np.cos(angle + turn), np.sin(angle + turn)])
        strokes += [end, tip]
    points = np.stack(strokes, axis=1).reshape(-1, 2)
    return points[:, 0], points[:, 1]


class FitViewBox(pg.ViewBox):
    """A view box whose View All (right-click menu) calls view_all() instead of fitting everything in it (D114): a
    colour map's image is drawn for its view, so View All zoomed out a little more every time."""

    def __init__(self, view_all):
        super().__init__()
        self.view_all = view_all

    def autoRange(self, *args, **kwargs):
        self.view_all()


class MarginalMap:
    """A map with the mean per row on its right (rotated: the row's y runs down the side, aligned with the map's
    y) and the mean per column below it (aligned with the map's x), in a GraphicsLayout at (row, col): the map
    takes (row, col), the row profile (row, col + 1), the column profile (row + 2, col); row + 1 is left for the
    controls below the row profile (RowRange). The profiles follow the map's zoom and pan. Positions in µm relative
    to origin_nm. row and col: where the map is now (a view may place the graphs again, D197)."""
    AXIS_PX = 64  # left axis width of the map and of the column profile, so that their x line up

    def __init__(self, layout: pg.GraphicsLayout, row: int, col: int, origin_nm, title: str, name: str, view_all):
        """name: what the map shows, for naming its graphs (e.g. "dx"); view_all(): the map's View All. A
        profile's View All fits its error axis only: the other one follows the map."""
        self.name, self.row, self.col = name, row, col
        self.map = mask_plot(origin_nm, title, data_unit_nm=1000, view_box=FitViewBox(view_all))
        self.rows = pg.PlotItem(viewBox=FitViewBox(lambda: self.rows.vb.enableAutoRange(x=True)),
                                axisItems={"left": style.MaskAxis("left", origin_nm[1], 1000)})
        self.columns = pg.PlotItem(viewBox=FitViewBox(lambda: self.columns.vb.enableAutoRange(y=True)),
                                   axisItems={"bottom": style.MaskAxis("bottom", origin_nm[0], 1000)})
        layout.addItem(self.map, row=row, col=col)
        layout.addItem(self.rows, row=row, col=col + 1)
        layout.addItem(self.columns, row=row + 2, col=col)
        style.style_plot(self.rows, "Mean per row", "error (nm)")
        style.style_plot(self.columns, "Mean per column", "x (µm)", "error (nm)")
        for plot in (self.map, self.rows, self.columns):
            plot.hideButtons()  # its "A" auto-ranged every axis, as View All did
        for plot in (self.map, self.columns):
            plot.getAxis("left").setWidth(self.AXIS_PX)
        self.zero = self.rows.addLine(x=0, pen=pg.mkPen(style.MUTED, style=QtCore.Qt.PenStyle.DashLine))
        self.column_zero = style.zero_line(self.columns)
        self.rows.setMouseEnabled(x=True, y=False)
        self.columns.setMouseEnabled(x=False, y=True)
        self.map.vb.sigRangeChanged.connect(self._follow)
        grid = layout.layout
        grid.setColumnStretchFactor(col, 4)
        grid.setColumnStretchFactor(col + 1, 1)
        grid.setRowStretchFactor(row, 3)
        grid.setRowStretchFactor(row + 2, 1)

    def add_profile(self, name: str, color: str, row_um=(), row_mean=(), column_um=(), column_mean=()):
        """One line in each profile: row_mean (nm) at the rows' y (µm), column_mean at the columns' x (µm).
        Returns the two lines (row, column), to change their data later."""
        pen = pg.mkPen(color, width=2)
        return self.rows.plot(row_mean, row_um, pen=pen, name=name), self.columns.plot(column_um, column_mean, pen=pen,
                                                                                       name=name)

    def _follow(self, *_):
        (x0, x1), (y0, y1) = self.map.vb.viewRange()
        self.rows.setYRange(y0, y1, padding=0)
        self.columns.setXRange(x0, x1, padding=0)


class RowRange(QtWidgets.QWidget):
    """The error range of one mean per row, in boxes just below it (D119): Auto, fitted to its values (the boxes
    show its range), or from the first box to the second (Enter applies and unticks Auto). A zoom with the mouse
    there shows its range in the boxes; View All there ticks Auto again. Over the figure (a child of it), so not in
    its images."""

    def __init__(self, plot: pg.PlotItem, figure: pg.GraphicsView):
        super().__init__(figure)
        self.plot, self.figure = plot, figure
        self.boxes = [QtWidgets.QDoubleSpinBox(decimals=2, minimum=-1e4, maximum=1e4, singleStep=0.5,
                                               keyboardTracking=False) for _ in range(2)]
        self.auto = QtWidgets.QCheckBox("Auto")
        self.auto.setChecked(True)
        self.setToolTip("Error range of this mean per row (nm). Auto: fitted to its values")
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        for widget in (self.boxes[0], QtWidgets.QLabel("to"), self.boxes[1], self.auto):
            row.addWidget(widget)
        self.auto.toggled.connect(self.apply)
        for box in self.boxes:
            box.valueChanged.connect(self.typed)
        plot.vb.sigXRangeChanged.connect(lambda *_: self.auto.isChecked() and self.show_range())
        plot.vb.sigRangeChangedManually.connect(self.zoomed)
        plot.vb.view_all = self.view_all  # its View All (FitViewBox)
        plot.geometryChanged.connect(self.place)

    def apply(self, *_):
        low, high = (box.value() for box in self.boxes)
        if self.auto.isChecked():
            self.plot.vb.enableAutoRange(x=True)
        elif low < high:
            self.plot.setXRange(low, high, padding=0)
        self.show_range()

    def typed(self, *_):
        self.set_auto(False)
        self.apply()

    def zoomed(self, *_):
        self.set_auto(False)
        self.show_range()

    def view_all(self):
        self.set_auto(True)
        self.apply()

    def set_auto(self, on: bool):
        self.auto.blockSignals(True)
        self.auto.setChecked(on)
        self.auto.blockSignals(False)

    def show_range(self):
        for box, value in zip(self.boxes, self.plot.vb.viewRange()[0]):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)

    def place(self):
        """Just below the plot, centred on its graph."""
        size = self.sizeHint()
        left = on_figure(self.figure, self.plot.vb).center().x() - size.width() // 2
        self.setGeometry(QtCore.QRect(QtCore.QPoint(left, on_figure(self.figure, self.plot).bottom() + 2), size))


RANGE_PENS = {  # the min and max lines of each kind of range of a mean per row (D127)
    "all": pg.mkPen(style.ALL_ROWS, width=1.5, style=QtCore.Qt.PenStyle.DotLine),
    "ramp": pg.mkPen(style.RAMP, width=1.5, style=QtCore.Qt.PenStyle.DashLine),
    "manual": pg.mkPen(style.MANUAL, width=1.5),
}


class RangeLines(QtWidgets.QWidget):
    """The range (max − min) of one mean per row, three ways, on one line just below its range boxes (D127): "all"
    over all its rows, "ramp" of its largest ramp (the profile split where it turns by more than the wiggle height,
    largest_ramp), "manual" between two lines dragged by hand. Each has a tick box (off at start) that draws its min
    and max on the graph as two vertical lines in its colour: for all and ramp the rows they come from circled and
    the ramp's rows shaded; the manual lines with their values at the top. The line of ranges is over the figure (a
    child of it), so not in its images; what it draws on the graph is."""
    NOISE_TIMES = 8  # Auto wiggle height: this many times the noise of the row means (noise_sigma)

    def __init__(self, plot: pg.PlotItem, figure: pg.GraphicsView, above: QtWidgets.QWidget):
        """above: the range boxes this line goes under."""
        super().__init__(figure)
        self.plot, self.figure, self.above = plot, figure, above
        self.row_y, self.mean = np.zeros(1), np.zeros(1)  # the profile: its rows' y (the plot's µm) and means
        self.height_nm = 0.0  # wiggle height, 0: Auto
        self.placed = False  # the manual lines: put on the first profile's min and max, then left to the user
        self.lines, self.items, self.boxes = {}, {}, {}
        for kind, pen in RANGE_PENS.items():
            manual = kind == "manual"
            label = {"label": "{value:+.2f}", "labelOpts": {
                "position": 0.97, "anchors": [(0, 0), (1, 0)], "color": style.TEXT,
                "fill": pg.mkBrush(255, 255, 255, 210)}} if manual else {}
            self.lines[kind] = [pg.InfiniteLine(angle=90, pen=pen, movable=manual,
                                                hoverPen=pg.mkPen(pen.color(), width=3), **label) for _ in range(2)]
            self.items[kind] = list(self.lines[kind])
            if not manual:  # the rows of the min and the max
                marks = pg.ScatterPlotItem(symbol="o", size=10, pen=pg.mkPen(pen.color(), width=1.5), brush=None)
                self.items[kind].append(marks)
            self.boxes[kind] = QtWidgets.QCheckBox()
            self.boxes[kind].setIcon(style.swatch(pen))
            self.boxes[kind].toggled.connect(lambda on, kind=kind: self.show_kind(kind, on))
        self.shade = pg.LinearRegionItem(orientation="horizontal", movable=False, brush=translucent(style.RAMP, 45),
                                         pen=pg.mkPen(None))
        self.items["ramp"].append(self.shade)
        for kind, items in self.items.items():
            for item in items:
                item.setZValue({"all": -5, "ramp": -5, "manual": 10}[kind])  # by hand: over the profile, to drag
                item.setVisible(False)
                plot.addItem(item, ignoreBounds=True)
        self.shade.setZValue(-20)
        self.marks = {kind: self.items[kind][2] for kind in ("all", "ramp")}
        for line in self.lines["manual"]:
            line.sigPositionChanged.connect(self.show_manual)

        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        for box in self.boxes.values():
            row.addWidget(box)
        row.addWidget(QtWidgets.QLabel("nm"))
        plot.geometryChanged.connect(self.place)

    def set_profile(self, row_y_um: np.ndarray, mean: np.ndarray):
        """The profile shown: its rows' y (the plot's µm, from the lowest up) and their means (nm)."""
        self.row_y, self.mean = row_y_um, mean
        if not self.placed:
            for line, value in zip(self.lines["manual"], (mean.min(), mean.max())):
                line.setValue(value)
            self.placed = True
        self.update_values()

    def set_height(self, height_nm: float):
        """Wiggles up to this height do not end a ramp; 0: Auto."""
        self.height_nm = height_nm
        self.update_values()

    def wiggle_height(self) -> float:
        return self.height_nm or self.NOISE_TIMES * noise_sigma(self.mean)

    def update_values(self):
        first, last = largest_ramp(self.mean, self.wiggle_height())
        self.shade.setRegion((self.row_y[first], self.row_y[last]))
        wiggle = f"{self.wiggle_height():.2g} nm" + (" (Auto)" if not self.height_nm else "")
        for kind, rows, what in (("all", slice(None), "the mean of all rows"),
                                 ("ramp", slice(first, last + 1), "the largest ramp, shaded (it ends where the "
                                  f"profile turns by more than {wiggle})")):
            y, values = self.row_y[rows], self.mean[rows]
            low, high = values.argmin(), values.argmax()
            for line, k in zip(self.lines[kind], (low, high)):
                line.setValue(values[k])
            self.marks[kind].setData([values[low], values[high]], [y[low], y[high]])
            self.show_range(kind, values[low], values[high], f"Lowest and highest of {what}, their rows circled")
        self.show_manual()

    def show_manual(self, *_):
        low, high = sorted(line.value() for line in self.lines["manual"])
        self.show_range("manual", low, high, "Two lines you drag on the graph")

    def show_range(self, kind: str, low: float, high: float, what: str):
        box = self.boxes[kind]
        box.setText(f"{kind} {high - low:.2f}")
        box.setToolTip(f"{what}: min {low:+.2f} nm, max {high:+.2f} nm, range {high - low:.2f} nm. Tick to draw them")
        self.place()

    def show_kind(self, kind: str, on: bool):
        for item in self.items[kind]:
            item.setVisible(on)

    def place(self):
        """Under the range boxes, centred on the graph, inside the figure."""
        size = self.sizeHint()
        left = on_figure(self.figure, self.plot.vb).center().x() - size.width() // 2
        left = max(0, min(left, self.figure.width() - size.width()))
        top = on_figure(self.figure, self.plot).bottom() + 4 + self.above.sizeHint().height()
        self.setGeometry(QtCore.QRect(QtCore.QPoint(left, top), size))


class CopyButton(QtWidgets.QToolButton):
    """A small Copy button over a graph's top-left corner, above its y axis (D120): copies the graph, with the items
    given (a map's colour bar), to the clipboard. Over the figure (a child of it), so not in its images; shown while
    the graph is."""

    def __init__(self, plot: pg.PlotItem, items: list, figure: pg.GraphicsView, name: str):
        super().__init__(figure)
        self.plot, self.figure = plot, figure
        self.setIcon(copy_icon())  # an icon: "Copy" covered the start of a mean per row's title
        self.setToolTip(f"Copy the {name} to the clipboard (paste it into a slide)")
        self.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setImage(style.render_graph(figure, items)))
        plot.geometryChanged.connect(self.place)
        plot.visibleChanged.connect(lambda: self.setVisible(plot.isVisible()))

    def place(self):
        self.setGeometry(QtCore.QRect(on_figure(self.figure, self.plot).topLeft() + QtCore.QPoint(2, 2),
                                      self.sizeHint()))


class SpectrumButton(QtWidgets.QToolButton):
    """A small button over a profile's top-right corner (D173) that opens its frequency analysis. Over the figure (a
    child of it), so not in its images; shown while the profile is."""

    def __init__(self, plot: pg.PlotItem, figure: pg.GraphicsView, open_it):
        super().__init__(figure)
        self.plot, self.figure = plot, figure
        self.setIcon(spectrum_icon())
        self.setToolTip("Frequency analysis of this profile, in a window of its own")
        self.clicked.connect(open_it)
        plot.geometryChanged.connect(self.place)
        plot.visibleChanged.connect(lambda: self.setVisible(plot.isVisible()))

    def place(self):
        corner = on_figure(self.figure, self.plot).topRight()
        self.setGeometry(QtCore.QRect(corner + QtCore.QPoint(-2 - self.sizeHint().width(), 2), self.sizeHint()))


def spectrum_icon() -> QtGui.QIcon:
    """A spectrum with one tall peak over its axis: the sign for frequency analysis (drawn at twice its size)."""
    pixmap = QtGui.QPixmap(32, 32)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setPen(QtGui.QPen(QtGui.QColor(style.MUTED), 2.5))
    painter.drawLine(3, 28, 29, 28)
    curve = QtGui.QPainterPath(QtCore.QPointF(3, 25))
    for x, y in ((8, 22), (12, 5), (16, 22), (20, 17), (23, 20), (26, 23), (29, 25)):
        curve.lineTo(x, y)
    painter.drawPath(curve)
    painter.end()
    return QtGui.QIcon(pixmap)


def windows_along(m) -> str:
    """The directions the moving windows slide along (MovingWindowResult.direction, D192), in words: 'y' (also every
    run saved before), 'x', 'x and y', or a unit vector such as '(0.71, 0.71)'."""
    if not len(m.direction):
        return "y"
    names = {"x" if abs(d[1]) < 1e-12 else "y" if abs(d[0]) < 1e-12 else f"({d[0]:.2f}, {d[1]:.2f})"
             for d in m.direction}
    return " and ".join(sorted(names))


def stripe_axes(r: ReleaseResult) -> np.ndarray:
    """(n_stripes,) the axis each stripe runs along: 0 (x) or 1 (y; every stripe of a run saved before D192)."""
    if not len(r.stripe_direction):
        return np.ones(r.stripe.max() + 1, dtype=int)
    return (np.abs(r.stripe_direction[:, 1]) >= np.abs(r.stripe_direction[:, 0])).astype(int)


def image_step(r: ReleaseResult, axis: int) -> float | None:
    """The tiles' step (nm) along x or y, whichever way the stripes run (D192): within the stripes that run along that
    axis, else between the stripes (their mean centres): the median distance between neighbouring tile centres; None
    if there is none (one stripe, across)."""
    stripes = np.unique(r.stripe)
    along = [s for s in stripes if stripe_axes(r)[s] == axis]
    if along:
        groups = [r.centers[r.stripe == s, axis] for s in along]
    else:
        groups = [np.array([r.centers[r.stripe == s, axis].mean() for s in stripes])]
    steps = np.concatenate([np.diff(np.sort(group)) for group in groups])
    steps = steps[steps > 1.0]
    return float(np.median(steps)) if len(steps) else None


def copy_icon() -> QtGui.QIcon:
    """Two sheets, one over the other: the usual sign for copy (drawn at twice its size, for sharp high-DPI)."""
    pixmap = QtGui.QPixmap(32, 32)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setPen(QtGui.QPen(QtGui.QColor(style.MUTED), 2.5))
    painter.setBrush(QtGui.QColor("white"))
    painter.drawRoundedRect(QtCore.QRectF(4, 3, 17, 20), 3, 3)
    painter.drawRoundedRect(QtCore.QRectF(11, 9, 17, 20), 3, 3)
    painter.end()
    return QtGui.QIcon(pixmap)


def on_figure(figure: pg.GraphicsView, item) -> QtCore.QRect:
    """A graphics item's rectangle on the figure widget, where widgets over it are placed."""
    return figure.mapFromScene(item.sceneBoundingRect()).boundingRect().translated(figure.viewport().pos())


ARROW_COLOURS = 32  # arrows are coloured by their length in this many steps of the colour scale


def jet_bar(values: tuple[float, float], label: str) -> pg.ColorBarItem:
    """A jet colour bar over values (low, high) with this axis label, in the figures' style."""
    bar = pg.ColorBarItem(values=values, colorMap=JET, width=18)
    axis = bar.getAxis("right")
    axis.setTextPen(pg.mkPen(style.TEXT))
    axis.setStyle(tickFont=QtGui.QFont(style.FONT, style.TICK_PT))
    axis.enableAutoSIPrefix(False)
    axis.setLabel(label, color=style.TEXT, **{"font-size": f"{style.LABEL_PT}pt"})
    return bar


def link_views(plots: list[pg.PlotItem]):
    """The plots show the same area: a zoom or pan with the mouse in one is copied to the others, as the same centre
    and the same scale (µm per pixel), so plots of different widths still agree. A hidden plot neither leads nor
    follows. Only the user's zooms and pans: copied while the window is resized, a range was taken from a plot laid
    out already and given to one not yet, which then showed less than it should (D114)."""
    def follow(source):
        def update(*_):
            if not source.isVisible() or source.vb.width() <= 0:
                return
            (x0, x1), y_range = source.vb.viewRange()
            per_pixel, centre = (x1 - x0) / source.vb.width(), (x0 + x1) / 2
            for target in plots:
                if target is not source and target.isVisible():
                    half = per_pixel * target.vb.width() / 2
                    target.vb.setRange(xRange=(centre - half, centre + half), yRange=y_range, padding=0)
        source.vb.sigRangeChangedManually.connect(update)
    for plot in plots:
        follow(plot)


class StripeSelector(QtWidgets.QPushButton):
    """A button whose drop-down lists the stripes, each with a tick box (all ticked at start), and an All button.
    changed() is called when the ticks change; the last ticked stripe cannot be unticked.
    The areas (D190) use it with noun "Areas", none ticked at start and none allowed (then every contact is shown)."""

    def __init__(self, labels: list[str], changed, noun: str = "Stripes", keep_one: bool = True,
                 tip: str = "The stripes whose contacts the maps and profiles show (a contact in the overlap of two "
                            "stripes belongs to both)"):
        super().__init__()
        self.changed, self.noun, self.keep_one = changed, noun, keep_one
        self.list = QtWidgets.QListWidget()
        self.set_labels(labels, range(len(labels)) if keep_one else [])
        self.list.itemChanged.connect(self._ticked)
        everything = QtWidgets.QPushButton("All")
        everything.clicked.connect(lambda: self.set_selected(range(self.list.count())))
        panel = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(panel)
        column.addWidget(self.list)
        column.addWidget(everything)
        menu = QtWidgets.QMenu(self)
        action = QtWidgets.QWidgetAction(menu)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        self.setMenu(menu)
        self.setToolTip(tip)
        self._label()

    def set_labels(self, labels: list[str], ticked):
        """The list replaced by these labels, those at the indices `ticked` ticked; changed() is not called."""
        self.list.blockSignals(True)
        self.list.clear()
        for k, label in enumerate(labels):
            item = QtWidgets.QListWidgetItem(label)
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.CheckState.Checked if k in ticked else QtCore.Qt.CheckState.Unchecked)
            self.list.addItem(item)
        self.list.blockSignals(False)
        self.setEnabled(bool(labels))
        self._label()

    def selected(self) -> list[int]:
        return [k for k in range(self.list.count())
                if self.list.item(k).checkState() == QtCore.Qt.CheckState.Checked]

    def set_selected(self, stripes, notify: bool = True):
        self.list.blockSignals(True)
        for k in range(self.list.count()):
            self.list.item(k).setCheckState(QtCore.Qt.CheckState.Checked if k in stripes else
                                            QtCore.Qt.CheckState.Unchecked)
        self.list.blockSignals(False)
        self._label()
        if notify:
            self.changed()

    def _ticked(self, item):
        if self.keep_one and not self.selected():  # keep one stripe
            self.list.blockSignals(True)
            item.setCheckState(QtCore.Qt.CheckState.Checked)
            self.list.blockSignals(False)
            return
        self._label()
        self.changed()

    def _label(self):
        n, total = len(self.selected()), self.list.count()
        if n or self.keep_one:
            self.setText(f"{self.noun}: all {total}" if n == total else f"{self.noun}: {n} of {total}")
        else:  # areas: none ticked shows every contact
            self.setText(f"{self.noun}: off" if total else f"{self.noun}: none drawn")


def tile_placements(r: ReleaseResult, origin_nm: np.ndarray, fits: list = ()) -> list[np.ndarray | None]:
    """Per tile the (3, 3) transform from its nominal place (nm relative to origin_nm) to where the Stitching tab's
    placement Stitched + affine puts it (D142), µm relative to origin_nm: its stitching shift and then its tile's affine
    (tile_affines; fits: areas calibrated on their own, whose tiles take their area's, area_tile_affines), as the
    registration errors correct the measured contacts. None: a tile not stitched, which has no position."""
    sem_shift = placement_corrections(r.stitch.corrections, r.design_stitch.corrections)["mean"][0]
    to_um = np.diag([1e-3, 1e-3, 1.0])
    placements = []
    for shift_nm, affine in zip(sem_shift, area_tile_affines(r, fits)):
        shift = np.eye(3)
        shift[:2, 2] = shift_nm
        placements.append(to_um @ recentre(affine, origin_nm) @ shift if np.isfinite(shift_nm).all() else None)
    return placements


def placed_image_item(r: ReleaseResult, tile: int, image: np.ndarray, full_shape, origin_nm: np.ndarray,
                      placement: np.ndarray) -> pg.ImageItem:
    """A tile's SEM image (read_display_images) as an item of a map whose data is in µm relative to origin_nm, at its
    placement (tile_placements). item.nominal: its pixels to its nominal place, to place it again (place_images)."""
    item = tile_image_item(image, r.centers[tile] - origin_nm, r.sizes[tile][0], full_shape,
                           r.sizes[tile][1] if r.horizontal_ls else None)  # at its nominal place, nm
    item.nominal = matrix_of(item.transform())
    item.setTransform(qtransform(placement @ item.nominal))
    return item


def placed_outlines(r: ReleaseResult, origin_nm: np.ndarray, placements: list) -> tuple[np.ndarray, np.ndarray]:
    """Every tile's outline at its placement (tile_placements; its nominal place if it has none), around its image: x, y
    as box_outlines gives them, µm relative to origin_nm."""
    x, y = box_outlines(tile_rectangles(r.centers - origin_nm, r.sizes))  # nominal, nm
    outlines = np.column_stack([x, y, np.ones(len(x))]).reshape(len(r.centers), -1, 3)
    to_um = np.diag([1e-3, 1e-3, 1.0])
    placed = np.concatenate([outline @ (to_um if placement is None else placement).T
                             for outline, placement in zip(outlines, placements)])
    return placed[:, 0], placed[:, 1]


def backdrop_items(r: ReleaseResult, images: list[tuple[np.ndarray, tuple]], origin_nm: np.ndarray, fits: list = ()
                   ) -> list[pg.ImageItem]:
    """The SEM images (read_display_images) as items of a map whose data is in µm relative to origin_nm (D198), each at
    its placement (tile_placements), so that each contact's image lies under its dot at its design position, off by its
    error at most (and, near a step between two windows, by the step: D142). A tile not stitched: no image."""
    return [placed_image_item(r, k, *images[k], origin_nm, placement)
            for k, placement in enumerate(tile_placements(r, origin_nm, fits)) if placement is not None]


def place_images(items: list[pg.ImageItem], r: ReleaseResult, origin_nm: np.ndarray, fits: list):
    """The items of backdrop_items moved to where other areas' fits place them (not made again: slow, D74)."""
    placed = [placement for placement in tile_placements(r, origin_nm, fits) if placement is not None]
    for item, placement in zip(items, placed, strict=True):
        item.setTransform(qtransform(placement @ item.nominal))


def area_key(area: Area) -> tuple:
    """What an area's own calibration (D228) depends on: its rectangle, not its name."""
    return area.x_nm, area.y_nm


class SEMBackdrop(QtWidgets.QWidget):
    """The SEM images behind a tab's maps (D198) and their controls, in one row: SEM images (off at start; enabled once
    the images are loaded, here or in another tab: the app reads them once for every tab), Map opacity (of the colour
    maps over the images, 100 % at start) and Load SEM images. Placed by backdrop_items; a map's items are made the
    first time it shows them (an item per tile and map is slow to make, D74). changed: the box or the opacity changed,
    so the maps are drawn again (the view's)."""
    changed = QtCore.Signal()

    def __init__(self, result: ReleaseResult, on_load=None):
        """on_load(): called by Load SEM images (None, or a result without images: the button disabled)."""
        super().__init__()
        self.result, self.images, self.busy = result, None, False
        self.fits = []  # the areas calibrated on their own that the maps show (place); none: the run's calibration
        self.items = {}  # map (PlotItem) -> its image items
        self.box = QtWidgets.QCheckBox("SEM images")
        self.box.setToolTip("The SEM images behind the maps, where the run's affine puts their contacts (the Stitching "
                            "tab's Stitched + affine). Enabled once loaded, here or in the Stitching tab")
        self.box.toggled.connect(lambda *_: self.changed.emit())
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal, minimum=0, maximum=100, value=100)
        self.opacity.setFixedWidth(120)
        self.opacity.setToolTip("Opacity of the colour maps over the SEM images")
        self.opacity_label = QtWidgets.QLabel("100 %")
        self.opacity.valueChanged.connect(self._opacity_changed)
        self.load_button = QtWidgets.QPushButton("Load SEM images")
        self.loadable = on_load is not None and bool(result.image_paths)
        self.load_button.setToolTip("Read the SEM images and show them behind the maps" if self.loadable else
                                    "No SEM images: this folder holds contour CSVs" if not result.image_paths else
                                    "Not available")
        if self.loadable:
            self.load_button.clicked.connect(lambda: on_load())
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        for widget in (self.box, QtWidgets.QLabel("  Map opacity"), self.opacity, self.opacity_label, self.load_button):
            row.addWidget(widget)
        self.update_state(busy=False)

    def set_images(self, images: list[tuple[np.ndarray, tuple]], show: bool):
        """The SEM images, once loaded (the app's, read_display_images); shown at once if this tab asked for them."""
        self.images = images
        self.update_state(self.busy)
        self.box.setChecked(show)

    def update_state(self, busy: bool):
        """Load SEM images only while they are not loaded and no job runs; the box and the opacity once loaded."""
        self.busy = busy
        loaded = self.images is not None
        self.box.setEnabled(loaded)
        self.opacity.setEnabled(loaded)
        self.load_button.setEnabled(self.loadable and not loaded and not busy)

    def shown(self) -> bool:
        return self.images is not None and self.box.isChecked()

    def map_opacity(self) -> float:
        """The opacity of the colour maps: as chosen while the images are shown, else opaque."""
        return self.opacity.value() / 100 if self.shown() else 1.0

    def place(self, fits: list, origin_nm: np.ndarray):
        """The images of the tiles of these areas (calibrated on their own, D228) placed by their area's affine, those
        of every map made so far and those to come; none: every tile by the run's, as at start."""
        if len(fits) == len(self.fits) and all(new is old for new, old in zip(fits, self.fits)):
            return
        self.fits = fits
        for items in self.items.values():
            place_images(items, self.result, origin_nm, fits)

    def show_in(self, plots: list[pg.PlotItem], origin_nm: np.ndarray):
        """The images behind each of these maps (data in µm relative to origin_nm) while shown, made the first time;
        else hidden."""
        for plot in plots:
            if self.shown() and plot not in self.items:
                self.items[plot] = backdrop_items(self.result, self.images, origin_nm, self.fits)
                for item in self.items[plot]:
                    plot.addItem(item, ignoreBounds=True)
                    item.setZValue(-200)  # below the colours; after addItem, which lifts it to its view box's -100
            for item in self.items.get(plot, []):
                item.setVisible(self.shown())

    def _opacity_changed(self, percent: int):
        self.opacity_label.setText(f"{percent} %")
        self.changed.emit()


class RegistrationView(QtWidgets.QWidget):
    def __init__(self, result: ReleaseResult, use_opengl: bool = True, edit_areas=None, on_calibration=None,
                 stacked: bool = False, on_load_images=None, on_fit_areas=None):
        """edit_areas(): opens the Areas window (the app's; None: no Areas... button). on_calibration(calibration):
        called when the other calibration is chosen in Calibration (D195; the app redoes it; None: no such chooser).
        stacked: the maps one above the other (View > Maps one above the other, D197; set_stacked). on_load_images():
        called by Load SEM images (D198; the app reads them, then calls set_images; None: that button disabled).
        on_fit_areas(areas): called when areas not calibrated on their own yet are ticked (D228; the app calibrates them
        in the background, then calls set_area_fits; None: calibrated here, at once)."""
        super().__init__()
        r = result
        self.result, self.stacked = r, stacked
        self.origin = np.round(r.design_nm.mean(axis=0), -3)  # whole µm
        distance, _ = cKDTree(r.design_nm).query(r.design_nm, k=2)
        self.pitch_nm = float(np.median(distance[:, 1]))
        self.dot_um = 0.4 * self.pitch_nm / 1000  # a disk of ~0.4 x the pitch when zoomed in
        self.in_stripe = contact_stripes(r.design_nm, r.centers, r.sizes, r.stripe)
        self.in_area = in_areas(r.design_nm, r.areas)
        # The areas calibrated on their own so far (D228): area_key -> its result (analysis.calibrated_area). Not saved:
        # made again when the area is ticked in the run opened again
        self.area_fits, self.on_fit_areas, self.busy = {}, on_fit_areas, False
        self.asked_areas = []  # those the app is calibrating now
        self.area_note = ""    # why a ticked area could not be calibrated, said once in the summary

        # One figure: the arrow map (arrows coloured by their length dr, profiles of dr, its own colour bar), then
        # the dx and dy colour maps (profiles of their own component, one shared colour bar). Same area in all.
        self.figure = figure(use_opengl)
        grid = self.figure.ci
        self.magnitude = "abs dy" if r.horizontal_ls else "dr"
        title = "|Δy| (nm)" if r.horizontal_ls else "Δr (nm)"
        self.arrow_panel = MarginalMap(grid, 0, 0, self.origin, title, "arrow", self.fit)
        self.arrow_profiles = [self.arrow_panel.add_profile(self.magnitude, style.DR)]
        self.arrows = [pg.PlotCurveItem(connect="pairs", pen=pg.mkPen(QtGui.QColor(*rgb[:3]), width=1), antialias=False)
                       for rgb in JET.getLookupTable(nPts=ARROW_COLOURS)]
        for item in self.arrows:
            self.arrow_panel.map.addItem(item)
        self.dr_bar = jet_bar((0.0, 1.0), title if r.horizontal_ls else "|measured − design| (nm)")
        self.dr_bar.sigLevelsChanged.connect(lambda *_: self.draw_arrows())
        grid.addItem(self.dr_bar, row=0, col=2)
        grid.layout.setColumnSpacing(2, 24)  # room between its axis label and the dx map's
        self.maps = []  # (MarginalMap, image, component)
        self.map_profiles = []
        self.components = (1,) if r.horizontal_ls else (0, 1)
        for slot, component in enumerate(self.components):
            name, color = (("Δx", style.DX), ("Δy", style.DY))[component]
            panel = MarginalMap(grid, 0, 3 + 2 * slot, self.origin, f"{name} (nm)", ("dx", "dy")[component],
                                self.fit)
            self.map_profiles.append(panel.add_profile(name, color))
            image = pg.ImageItem(axisOrder="row-major")
            image.setZValue(-100)  # under the grid lines
            panel.map.addItem(image)
            self.maps.append((panel, image, component))
        self.color_bar = jet_bar((-1.0, 1.0), "measured − design (nm)")
        self.color_bar.sigLevelsChanged.connect(lambda *_: self.draw_maps())
        grid.addItem(self.color_bar, row=0, col=3 + 2 * len(self.components))
        self.panels = [self.arrow_panel] + [panel for panel, _, _ in self.maps]
        self.side_by_side = [panel.col for panel in self.panels]  # each map's column side by side (place_graphs)
        link_views([panel.map for panel in self.panels])
        self.redraw = QtCore.QTimer(self, singleShot=True, interval=50)
        self.redraw.timeout.connect(self.draw_maps)
        for panel, _, _ in self.maps:
            panel.map.vb.sigRangeChanged.connect(lambda *_: self.redraw.start())
            panel.map.vb.sigResized.connect(lambda *_: self.redraw.start())
        # The maps show the contacts' full height (fit) until the user zooms or pans one: then a change of values
        # keeps the area shown.
        self.fitted = True
        for panel in self.panels:
            panel.map.vb.sigRangeChangedManually.connect(lambda *_: setattr(self, "fitted", False))

        self.arrow_scale = QtWidgets.QDoubleSpinBox(decimals=0, minimum=1, maximum=1e7)
        self.arrow_scale.setToolTip("Arrows are drawn this many times longer than the error")
        self.arrow_scale.valueChanged.connect(self.draw_arrows)
        self.arrow_key = QtWidgets.QLabel()

        # Every contact, or the mean over the contacts in each cell of a square grid.
        self.values = QtWidgets.QComboBox()
        self.values.addItems(["Every L/S centre" if r.horizontal_ls else "Every contact", "Grid average"])
        self.values.setToolTip("Grid average: one value per square cell, the mean of the contacts in it; the means "
                               "per row and per column then average the contacts of each row and column of cells")
        area = np.prod(np.maximum(np.ptp(r.design_nm, axis=0) / 1000, 1e-3))  # µm²
        self.cell = QtWidgets.QDoubleSpinBox(decimals=3, minimum=0.01, maximum=1e4, suffix=" µm", singleStep=0.1)
        self.cell.setValue(max(nice_number(np.sqrt(area / 2000)), nice_number(self.pitch_nm / 1000) * 2))  # ~2000 cells
        self.cell.setToolTip("Grid cell size (square)")
        self.grid_lines = QtWidgets.QCheckBox("Grid lines")
        self.grid_lines.setToolTip("Grid lines on the maps")
        self.grid_lines.setChecked(True)
        self.grid_lines.toggled.connect(self.show_grid_lines)
        low, high = stripe_boxes(r.centers, r.sizes, r.stripe)
        across = 1 - stripe_axes(r)  # each stripe named by its range across it (D192)
        self.stripes = StripeSelector([f"Stripe {k + 1}  ({'xy'[a]} {low[k, a] / 1000:.1f} to {high[k, a] / 1000:.1f} µm)"
                                       for k, a in enumerate(across)], self.select_stripes)
        # The areas the user drew (D190): none ticked at start (every contact, the run's errors); ticked, only their
        # contacts, after an affine fitted on each area alone (D228)
        self.areas = StripeSelector([area.name for area in r.areas], self.tick_areas, "Areas", keep_one=False)
        self.enable_areas()
        self.area_button = QtWidgets.QPushButton("Areas...")
        self.area_button.setToolTip("Draw, name, save or load the areas")
        if edit_areas is None:
            self.area_button.hide()
        else:
            self.area_button.clicked.connect(edit_areas)
        # Horizontal L/S: lines and spaces, or one of them (D186), as the L/S CD tab tells them apart; shown only,
        # the residuals stay the run's
        self.show_label, self.show_band = QtWidgets.QLabel("   Show:"), QtWidgets.QComboBox()
        self.show_band.addItems([label for label, _, _ in SHOW_BANDS])
        self.show_band.currentIndexChanged.connect(self.select_stripes)
        if not r.horizontal_ls:
            self.show_label.hide()
            self.show_band.hide()
        elif r.line_space_cd is None:
            self.show_band.setEnabled(False)
            self.show_band.setToolTip("This run was saved before MaskReg told lines and spaces apart. Restart the "
                                      "analysis to show them apart.")
        else:
            self.show_band.setToolTip("Show only the line centres or only the space centres on the maps, the means "
                                      "per row and per column and their frequency analysis. The errors stay those "
                                      "of the run's affine, fitted on every L/S centre.")
        self.backdrop = SEMBackdrop(r, on_load_images)  # the SEM images behind the maps (D198)
        self.backdrop.changed.connect(self.show_images)
        # The calibration (D195): the other one is redone on the run's contacts (on_calibration, the app's)
        self.calibration_label, self.calibration = QtWidgets.QLabel("   Calibration:"), QtWidgets.QComboBox()
        self.calibration.addItems([CALIBRATION_LABELS[name] for name in CALIBRATIONS])
        self.calibration.setToolTip(
            "Horizontal L/S is calibrated by the moving window along y" if r.horizontal_ls else
            "The affine removed before the errors are shown: a moving window along the stripes, or one RANSAC affine "
            "for the whole run. The areas ticked in Areas each get their own. Choosing the other redoes only the "
            "calibration")
        self.update_state(busy=False)
        if on_calibration is None:
            self.calibration_label.hide()
            self.calibration.hide()
        else:
            self.calibration.currentIndexChanged.connect(
                lambda k: on_calibration(CALIBRATIONS[k]) if CALIBRATIONS[k] != r.settings.calibration else None)
        self.columns_box = QtWidgets.QCheckBox("Mean per column")
        self.columns_box.setToolTip("Show the mean per column below each map")
        self.columns_box.toggled.connect(self.show_columns)
        self.symbol_size = QtWidgets.QSpinBox(minimum=0, maximum=50, suffix=" px", specialValueText="Auto")
        self.symbol_size.setToolTip("Size of the contacts on the dx and dy maps, pixels across at every zoom. Auto: "
                                    "a disk of 0.8 x the pitch, which grows as you zoom in")
        self.symbol_size.valueChanged.connect(lambda *_: self.draw_maps())
        self.line_width = QtWidgets.QSpinBox(minimum=1, maximum=10, value=2, suffix=" px")
        self.line_width.setToolTip("Width of the lines of the means per row and per column")
        self.line_width.valueChanged.connect(self.set_line_width)
        # A point of a mean per row averaged over very few contacts (one off the others' rows) can stand out as a
        # spike: left out on request (D219), of the means per row only. 1 at start: every row, as before
        self.min_contacts = QtWidgets.QSpinBox(minimum=1, maximum=100000, keyboardTracking=False)
        self.min_contacts.setToolTip("A point of a mean per row averaged over fewer contacts is left out of its line, "
                                     "its ranges, its frequency analysis and Copy profiles. The maps and the means "
                                     "per column keep every contact")
        self.min_contacts.valueChanged.connect(lambda *_: self.draw_profiles())
        self.left_out = QtWidgets.QLabel()
        self.left_out.setToolTip("Rows whose point is left out of at least one mean per row")
        # Each mean per row has its error range in boxes just below it (D119), and under them its range three ways
        # (D127), in a row of the figure left for them: one below the maps side by side, one below each map stacked.
        self.row_ranges = [RowRange(panel.rows, self.figure) for panel in self.panels]
        self.range_lines = [RangeLines(panel.rows, self.figure, boxes)
                            for panel, boxes in zip(self.panels, self.row_ranges)]
        self.rooms = [QtWidgets.QGraphicsWidget() for _ in self.panels]
        for room in self.rooms:
            room.setMinimumHeight(self.row_ranges[0].sizeHint().height() + self.range_lines[0].sizeHint().height() + 6)
            room.setMaximumHeight(room.minimumHeight())
        grid.addItem(self.rooms[0], row=1, col=0)
        self.wiggle = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0, maximum=1e3, singleStep=0.05, suffix=" nm",
                                               specialValueText="Auto", keyboardTracking=False)
        self.wiggle.setToolTip("Wiggles up to this height do not end a ramp of a mean per row (its range is under it, "
                               f"\"ramp\"). Auto: {RangeLines.NOISE_TIMES} x the noise of each mean per row")
        self.wiggle.valueChanged.connect(lambda height: [lines.set_height(height) for lines in self.range_lines])

        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        copy_profiles = QtWidgets.QPushButton("Copy profiles")
        copy_profiles.setToolTip("Copy the mean per row and per column (µm; dx, dy, dr nm) to the clipboard, "
                                 "tab-separated (pastes into Excel)")
        copy_profiles.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(self.profiles_text("\t")))
        export_profiles = QtWidgets.QPushButton("Export profiles CSV...")
        export_profiles.clicked.connect(self.export_profiles)
        map_data = QtWidgets.QPushButton("Map data")
        map_data.setToolTip("All measured points across the run; with areas ticked, those of the areas, after their own "
                            "affine. x and y are mask coordinates in µm, dx and dy are registration errors in nm.")
        map_menu = QtWidgets.QMenu(map_data)
        map_menu.addAction("Copy TSV", lambda: self.copy_map_data("\t"))
        map_menu.addAction("Copy CSV", lambda: self.copy_map_data(","))
        map_menu.addAction("Export CSV...", lambda: self.export_map_data("csv", ","))
        map_menu.addAction("Export TSV...", lambda: self.export_map_data("tsv", "\t"))
        map_data.setMenu(map_menu)
        self.copy_buttons = []  # one over every graph (D120)
        for panel in self.panels:
            for plot, items, name in self.graphs_of(panel):
                style.graph_actions(plot, self.figure, items, name)
                self.copy_buttons.append(CopyButton(plot, items, self.figure, name))
        self.spectrum_buttons = []  # one over every mean per row and per column (D173)
        for panel in self.panels:
            for plot, along in ((panel.rows, "rows"), (panel.columns, "columns")):
                open_it = lambda *_, panel=panel, along=along: self.open_spectrum(panel, along)
                plot.vb.menu.addAction("Frequency analysis...", open_it)
                self.spectrum_buttons.append(SpectrumButton(plot, self.figure, open_it))

        controls = QtWidgets.QHBoxLayout()
        for widget in (self.stripes, self.areas, self.area_button, self.show_label, self.show_band,
                       QtWidgets.QLabel("   Values:"), self.values,
                       QtWidgets.QLabel("cell"), self.cell,
                       QtWidgets.QLabel("  "), self.grid_lines, QtWidgets.QLabel("   Arrow scale ×"), self.arrow_scale,
                       self.arrow_key, self.calibration_label, self.calibration):
            controls.addWidget(widget)
        controls.addStretch(1)
        for button in [copy_profiles, export_profiles] + style.image_menus(self.shown_graphs):
            controls.addWidget(button)
        row_controls = QtWidgets.QHBoxLayout()
        for widget in (self.columns_box, QtWidgets.QLabel("    Symbol size"), self.symbol_size,
                       QtWidgets.QLabel("   Line width"), self.line_width,
                       QtWidgets.QLabel("   Mean per row over at least"), self.min_contacts, self.left_out,
                       QtWidgets.QLabel("   Ramp wiggles up to"), self.wiggle, QtWidgets.QLabel("   "), self.backdrop):
            row_controls.addWidget(widget)
        row_controls.addStretch(1)
        row_controls.addWidget(map_data)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.summary)
        layout.addLayout(controls)
        layout.addLayout(row_controls)
        layout.addWidget(self.figure, stretch=1)

        self.values.currentIndexChanged.connect(self.set_values)
        self.cell.valueChanged.connect(self.set_values)
        self.show_grid_lines(True)
        self.show_columns(False)
        if stacked:
            self.place_graphs()
        self.select_stripes()

    def select_stripes(self):
        """Show the contacts of the ticked stripes (and of the ticked areas, if any, D190; horizontal L/S: and the
        lines, spaces or both chosen in Show, D186): their maps, profiles, colour scales and summary, the view on them.
        The errors are those of the run's calibration (the moving-window affine, every contact or per stripe, or the
        RANSAC affine), not fitted again for the stripes; with areas ticked, those of the same kind of calibration
        fitted on each area's contacts alone (D228), an area still to be calibrated (tick_areas) left out until it is."""
        r, s = self.result, self.result.settings
        selected = self.stripes.selected()
        shown = self.in_stripe[:, selected].any(axis=1)
        note, self.area_note = self.area_note, ""
        if not (shown & corrected(r.moving)).any():  # as the last ticked stripe, a choice that leaves nothing is not taken
            note += "No contact of the ticked stripes is corrected: every stripe shown. "
            selected = list(range(self.in_stripe.shape[1]))
            self.stripes.set_selected(selected, notify=False)
            shown = self.in_stripe.any(axis=1)
        areas = [k for k in self.areas.selected() if area_key(r.areas[k]) in self.area_fits]
        fits = [self.area_fits[area_key(r.areas[k])] for k in areas]
        errors = mean_errors(fits) if areas else r.moving  # of every contact; NaN outside the areas
        if areas:  # D190: only the contacts of the ticked areas
            inside = shown & self.in_area[:, areas].any(axis=1)
            if (inside & corrected(errors)).any():
                shown = inside
            else:  # as the last ticked stripe, a choice that would leave nothing is not taken
                note += "Nothing of the ticked stripes lies in the ticked areas: areas off. "
                areas, fits, errors = [], [], r.moving
                self.areas.set_selected([], notify=False)
        self.errors = errors
        self.data_rows = self.in_area[:, areas].any(axis=1) if areas else np.ones(len(r.design_nm), bool)  # Map data's
        self.backdrop.place(fits, self.origin)
        has_error = corrected(errors)
        uncorrected = int((shown & ~has_error).sum())
        shown &= has_error  # D192: a contact without a window of 3 contacts has no error to show
        self.band = None if r.line_space_cd is None else SHOW_BANDS[self.show_band.currentIndex()][2]
        if self.band is not None:  # a centre known as neither line nor space is shown only with both
            one = shown & (r.line_space_cd.band == self.band)
            if one.any():
                shown = one
            else:  # as the last ticked stripe, a choice that would leave nothing is not taken
                note += f"No {SHOWN_FEATURES[self.band]} in the ticked stripes: lines and spaces shown. "
                self.band = None
                self.show_band.blockSignals(True)
                self.show_band.setCurrentIndex(0)
                self.show_band.blockSignals(False)
        self.features = SHOWN_FEATURES[self.band] if r.horizontal_ls else "contacts"
        self.min_contacts.setSuffix(f" {self.features}")  # "1 contact", "3 contacts" (D219)
        self.min_contacts.setSpecialValueText(f"1 {self.features[:-1]}")
        # Pattern contours (D217): a contact measured one way only has dx or dy alone (along an axis) or neither
        # (oblique), NaN where not measured; its arrow is its value along its way, and it has no dr
        self.design_nm, self.error_nm = r.design_nm[shown], errors.residuals[shown]
        self.arrow_nm = error_vectors(errors, r.across)[shown]
        if r.horizontal_ls:
            self.error_nm[:, 0] = 0  # draw vertical arrows; the run keeps the unmeasured x residual as NaN
            self.arrow_nm = self.error_nm
        one_way = np.isfinite(errors.across_nm[shown]) if len(errors.across_nm) else np.zeros(len(self.error_nm), bool)
        self.position_um = (self.design_nm - self.origin) / 1000
        length = np.linalg.norm(self.error_nm, axis=1)
        self.values_nm = np.column_stack([self.error_nm, length])  # dx, dy, dr of every contact (NaN: not measured)
        self.contact_rows = row_means(self.design_nm[:, 1], self.values_nm, s.row_gap_nm)[:2]  # (y, mean)
        self.contact_row_count = value_counts(row_means, self.design_nm[:, 1], self.values_nm, s.row_gap_nm)
        self.contact_columns = row_means(self.design_nm[:, 0], self.values_nm, s.row_gap_nm)[:2]  # (x, mean)
        limit = finite_percentile(np.abs(self.error_nm[:, self.components]), 99) or 1.0
        self.color_bar.setLevels((-limit, limit))
        self.dr_bar.setLevels((0.0, finite_percentile(np.linalg.norm(self.arrow_nm, axis=1), 99) or 1.0))

        along = windows_along(errors)
        window = f"moving-window affine: window {s.moving_window_um:g} µm, step {s.moving_step_um:g} µm" + \
            (f", along {along}" if along != "y" else "")
        fitted = "fitted per stripe, every image by its own stripe's windows" if s.moving_window_per_stripe else \
            "fitted per group of stripes side by side, every image by its own group's windows" if len(errors.group) \
            else "fitted on every contact"
        measured = "measured (SEM, in-image distortion removed)" if r.intrafield is not None else "measured (SEM)"
        total = self.in_stripe.shape[1]
        stripes = f"all {total} stripes" if len(selected) == total else \
            f"stripe(s) {', '.join(str(k + 1) for k in selected)} of {total}"
        names = [escaped(r.areas[k].name) for k in areas]
        if areas:
            stripes += f" in area{'s' if len(areas) > 1 else ''} {', '.join(names)}"
        self.stripes_text = stripes
        if r.horizontal_ls:
            fitted = "per stripe" if s.moving_window_per_stripe else "across stripes"
            if self.band is not None:
                fitted += ", on every L/S centre"
            dy = self.error_nm[:, 1]
            summary = (f"mean dy {dy.mean():+.2f} nm, 3σ {3 * dy.std():.2f} nm, max |dy| {np.abs(dy).max():.2f} nm. "
                       "X is unmeasured")
        else:
            summary = summary_text(self.error_nm)
            if one_way.any():  # D217: dx, dy over the contacts that have them, max |error| over those measured both ways
                oblique = int((one_way & np.isnan(self.error_nm).all(axis=1)).sum())
                summary = (f"{(~one_way).sum()} measured both ways, {one_way.sum()} across only"
                           + (f" ({oblique} oblique: arrows only)" if oblique else "") + f"; {summary}")
        if uncorrected:
            summary += (f". {uncorrected} {self.features} of these stripes are not corrected (no window of 3 contacts "
                        f"in their stripes) and not shown")
        calibration, about = f"{window}, {fitted}", ""
        if s.calibration == RANSAC_AFFINE:  # one affine for the run (D195): its inliers and terms are the run's
            calibration = "RANSAC affine, one for the whole run"
            about = f" RANSAC affine: {ransac_text(r.moving, r.design_nm, r.across)}."
        if areas:  # D228: fitted on their contacts, not on the run's
            whose = "this area's contacts alone" if len(areas) == 1 else "the contacts of each of these areas alone"
            per = " per stripe" if s.moving_window_per_stripe else \
                " per group of stripes side by side" if len(errors.group) else ""
            calibration = f"{window}, <b>fitted{per} on {whose}</b>"
            if s.calibration == RANSAC_AFFINE:
                calibration = f"RANSAC affine, <b>fitted on {whose}</b>"
                about = "".join(f" RANSAC affine of {name}: {ransac_text(m, r.design_nm, r.across)}."
                                for name, m in zip(names, fits))
        self.summary.setText(f"{note}<b>{len(self.error_nm)} {self.features}</b> of {stripes}, {len(self.contact_rows[0])} rows, "
                             f"{len(self.contact_columns[0])} columns. Error = {measured} − design after the "
                             f"{calibration}: {summary}.{about}")
        self.fitted = True  # show them all
        self.set_values()

    def update_state(self, busy: bool):
        """The Calibration chooser (D195): disabled while a job runs and for horizontal L/S (y only, by the moving
        window); between jobs it shows the run's calibration, so that a choice whose run was cancelled or failed goes
        back to it. And Load SEM images (D198). Between jobs too, the areas whose calibration was cancelled or failed are
        unticked, and those ticked while a job ran are calibrated (D228)."""
        self.busy = busy
        self.calibration.setEnabled(not busy and not self.result.horizontal_ls)
        if not busy:
            self.calibration.blockSignals(True)
            self.calibration.setCurrentIndex(CALIBRATIONS.index(self.result.settings.calibration))
            self.calibration.blockSignals(False)
        self.backdrop.update_state(busy)
        if not busy and (self.asked_areas or self.areas_to_fit()):
            self.untick(self.asked_areas)
            self.asked_areas = []
            self.tick_areas()

    def set_images(self, images: list[tuple[np.ndarray, tuple]], show: bool):
        """The SEM images, loaded by the app (D198): the box enabled, and ticked if this tab asked for them."""
        self.backdrop.set_images(images, show)

    def show_images(self):
        """The SEM images behind the three maps or not (D198), then the colour maps drawn again: transparent between the
        contacts while the images are shown, at the opacity chosen."""
        self.backdrop.show_in([panel.map for panel in self.panels], self.origin)
        self.draw_maps()

    def set_areas(self, areas: list[Area]):
        """New areas (the Areas window's OK; D190): in the chooser, those ticked before by name still ticked, calibrated
        again where their rectangle changed."""
        ticked = {self.result.areas[k].name for k in self.areas.selected()}
        self.result.areas = areas
        self.in_area = in_areas(self.result.design_nm, areas)
        self.areas.set_labels([area.name for area in areas],
                              [k for k, area in enumerate(areas) if area.name in ticked])
        self.enable_areas()
        self.select_stripes()  # at once without the areas gone; those still to be calibrated once they are
        if self.areas_to_fit():
            self.tick_areas()

    def enable_areas(self):
        """Areas greyed out without areas, and for a run saved before D193, which lacks what calibrating a part of it
        takes."""
        known = self.result.observations is not None
        self.areas.setEnabled(bool(self.result.areas) and known)
        self.areas.setToolTip(
            "Fit the affine chosen in Calibration on the contacts of each ticked area alone and show only them (a "
            "contact in two areas: the mean of both). None ticked: every contact, the run's affine" if known else
            "This run was saved before MaskReg kept what an area's own affine takes. Restart the analysis")

    def areas_to_fit(self) -> list[Area]:
        """The ticked areas not calibrated on their own yet."""
        return [self.result.areas[k] for k in self.areas.selected()
                if area_key(self.result.areas[k]) not in self.area_fits]

    def tick_areas(self):
        """The ticks of Areas changed (D228): an area ticked for the first time is calibrated on its own (by the app in
        the background; one ticked while a job runs, once that has ended, update_state), then the ticked ones shown."""
        missing = self.areas_to_fit()
        if not missing:
            self.select_stripes()
        elif self.on_fit_areas is None:
            self.set_area_fits(missing, calibrated_areas(self.result, missing))
        elif not self.busy:
            self.asked_areas = missing
            self.on_fit_areas(missing)

    def set_area_fits(self, areas: list[Area], fits: list):
        """These areas calibrated on their own (analysis.calibrated_areas): shown as far as they are still ticked. One
        that could not be is unticked, and the summary says why."""
        self.asked_areas = []
        failed = [(area, why) for area, why in zip(areas, fits) if isinstance(why, str)]
        self.area_fits.update({area_key(area): fit for area, fit in zip(areas, fits) if not isinstance(fit, str)})
        self.untick([area for area, _ in failed])
        self.area_note = "".join(f"Area {escaped(area.name)} not calibrated: {escaped(why)}. " for area, why in failed)
        self.select_stripes()

    def untick(self, areas: list[Area]):
        keys = {area_key(area) for area in areas}
        self.areas.set_selected([k for k in self.areas.selected() if area_key(self.result.areas[k]) not in keys],
                                notify=False)

    def grid_mode(self) -> bool:
        return self.values.currentIndex() == 1

    def set_values(self, *_):
        """Every contact or the grid average: the grid and the profiles computed again, the arrow scale reset, the
        maps fitted again unless zoomed, then drawn."""
        self.cell.setEnabled(self.grid_mode())
        self.symbol_size.setEnabled(not self.grid_mode())  # grid average: cells, no symbols
        corner, mean, _ = grid_means(self.design_nm, self.error_nm, self.cell.value() * 1000)  # NaN skipped
        self.grid_corner_um, self.grid_mean = (corner - self.origin) / 1000, mean
        self.draw_profiles()
        vectors = self.arrow_vectors()[1]
        largest = float(np.percentile(np.linalg.norm(vectors, axis=1), 99)) if len(vectors) else 1.0
        spacing_nm = self.cell.value() * 1000 if self.grid_mode() else self.pitch_nm
        self.arrow_scale.blockSignals(True)
        self.arrow_scale.setValue(nice_number(0.5 * spacing_nm / (largest or 1.0)))  # largest arrows ~ half a spacing
        self.arrow_scale.blockSignals(False)
        if self.fitted:
            self.fit()
        self.draw_arrows()
        self.draw_maps()

    def draw_profiles(self):
        """The means per row and per column: of each row and column of contacts, or in grid average of the contacts
        of each row and column of cells, at its centre (D125); the points of the means per row over too few contacts
        left out (leave_out_rows, D219)."""
        if self.grid_mode():
            cell_nm = self.cell.value() * 1000
            self.row_y, self.row_mean, _ = band_means(self.design_nm[:, 1], self.values_nm, cell_nm)
            row_count = value_counts(band_means, self.design_nm[:, 1], self.values_nm, cell_nm)
            self.column_x, self.column_mean, _ = band_means(self.design_nm[:, 0], self.values_nm, cell_nm)
        else:
            (self.row_y, self.row_mean), (self.column_x, self.column_mean) = self.contact_rows, self.contact_columns
            row_count = self.contact_row_count
        self.leave_out_rows(row_count)
        row_um, column_um = (self.row_y - self.origin[1]) / 1000, (self.column_x - self.origin[0]) / 1000
        # each profile over the rows and columns that have its component (D217: a row of pieces of vertical lines has
        # no dy, nor dr)
        for k, (row_line, column_line) in zip((*self.components, 2), self.map_profiles + self.arrow_profiles):
            rows, columns = np.isfinite(self.row_mean[:, k]), np.isfinite(self.column_mean[:, k])
            row_line.setData(self.row_mean[rows, k], row_um[rows])
            column_line.setData(column_um[columns], self.column_mean[columns, k])
        for lines, k in zip(self.range_lines, (2, *self.components)):
            rows = np.isfinite(self.row_mean[:, k])
            lines.setVisible(bool(rows.any()))
            if rows.any():
                lines.set_profile(row_um[rows], self.row_mean[rows, k])

    def leave_out_rows(self, count: np.ndarray):
        """Mean per row over at least (D219): each point of the means per row averaged over fewer contacts (count:
        per row and value, value_counts) made NaN, as a value not measured (D217), so that its line, its ranges, its
        frequency analysis and Copy profiles leave it out; a row left with no point taken out (one that had none
        before stays). While above 1, how many rows lost a point, beside the box."""
        few = (count < self.min_contacts.value()) & np.isfinite(self.row_mean)
        shown = np.where(few, np.nan, self.row_mean)
        keep = np.isfinite(shown).any(axis=1) | ~np.isfinite(self.row_mean).any(axis=1)
        self.row_y, self.row_mean = self.row_y[keep], shown[keep]
        lost = int(few.any(axis=1).sum())
        self.left_out.setText(f"{lost} of {len(few)} rows left out" if self.min_contacts.value() > 1 else "")

    def extent(self) -> tuple[np.ndarray, np.ndarray]:
        """(low, high) x and y, µm, of what the maps show when fitted: the contacts shown with half a pitch around
        them (their disks; arrows half a pitch long), or every cell of the grid."""
        if self.grid_mode():
            rows, cols = self.grid_mean.shape[:2]
            return self.grid_corner_um, self.grid_corner_um + np.array([cols, rows]) * self.cell.value()
        half = self.pitch_nm / 2000
        return self.position_um.min(axis=0) - half, self.position_um.max(axis=0) + half

    def fit(self):
        """Side by side, every map shows the full height of the extent, centred on it in x, as wide as the map is:
        only y is fitted (D117). The x range asked for is one pitch wide: with equal x and y scales the view box
        widens it to the map, now and after any resize, so the fit holds and y never moves with the map's width.
        Stacked (D197), every map shows the whole extent: both ranges asked for, the view box widens one of them to
        the map's shape, now and after any resize."""
        low, high = self.extent()
        centre, half = (low[0] + high[0]) / 2, self.pitch_nm / 2000
        x_range = (low[0], high[0]) if self.stacked else (centre - half, centre + half)
        for panel in self.panels:
            panel.map.vb.setRange(xRange=x_range, yRange=(low[1], high[1]), padding=0)
        self.fitted = True

    def set_stacked(self, on: bool):
        """View > Maps one above the other (D197): the graphs placed again at once, nothing computed again; maps
        fitted before are fitted for the new layout, a zoom or pan is kept."""
        self.stacked = on
        self.place_graphs()
        if self.fitted:
            self.fit()

    def place_graphs(self):
        """Side by side as built: the maps in row 0, each with its mean per row on its right, the dr colour bar
        after the arrows and the dx and dy one after the last map; row 1 left for the range boxes, the means per
        column in row 2 while ticked (D118). Stacked (D197): map k in row 2k across the figure, its mean per row on its
        right, the dr colour bar beside the arrows and the dx and dy one beside the last map; in the row below, its
        mean per column while ticked and, beside it under the mean per row, the room for the range boxes (a row of
        their own under every map would leave the maps no height with the means per column shown). The same stretch
        factors in both, so each map keeps its means as they are. The grid forgets the stretch and spacing of a row
        or column once nothing is in it or after it, so they are set again here as built; the means per column's row
        is not, as it had forgotten its own once they were hidden (an empty row given a stretch would take room)."""
        grid = self.figure.ci.layout
        while grid.count():  # every graph out of the grid, then back where this layout puts it
            grid.removeAt(0)
        for k, (panel, col) in enumerate(zip(self.panels, self.side_by_side)):
            panel.row, panel.col = (2 * k, 0) if self.stacked else (0, col)
            grid.addItem(panel.map, panel.row, panel.col)
            grid.addItem(panel.rows, panel.row, panel.col + 1)
            if self.columns_box.isChecked():
                grid.addItem(panel.columns, self.columns_row(panel), panel.col)
        grid.addItem(self.dr_bar, 0, 2)
        grid.addItem(self.color_bar, self.panels[-1].row, 2 if self.stacked else 3 + 2 * len(self.components))
        for k, room in enumerate(self.rooms):
            used = self.stacked or k == 0
            room.setVisible(used)
            if used:
                grid.addItem(room, *((2 * k + 1, 1) if self.stacked else (1, 0)))
        for panel in self.panels:  # as MarginalMap's
            grid.setRowStretchFactor(panel.row, 3)
            grid.setColumnStretchFactor(panel.col, 4)
            grid.setColumnStretchFactor(panel.col + 1, 1)
        grid.setColumnSpacing(2, 24)  # as built: room between the dr colour bar's label and the dx map's axis

    def arrow_vectors(self) -> tuple[np.ndarray, np.ndarray]:
        """Arrow starts (µm, relative to the origin) and errors (nm): every contact, or every cell's mean at its
        centre."""
        if not self.grid_mode():
            return self.position_um, self.arrow_nm
        # a cell with dx or dy (D217: pieces of lines give one of them; the other drawn as 0, an oblique one not at
        # all in grid average)
        rows, cols = np.nonzero(np.isfinite(self.grid_mean[:, :, :2]).any(axis=2))
        centres = self.grid_corner_um + (np.column_stack([cols, rows]) + 0.5) * self.cell.value()
        return centres, np.nan_to_num(self.grid_mean[rows, cols, :2])

    def show_grid_lines(self, on: bool):
        for panel in self.panels:
            panel.map.showGrid(x=on, y=on, alpha=0.35)

    def show_columns(self, on: bool):
        """The means per column below the maps, hidden unless ticked (D118). Hidden, they are taken out of the
        layout, which kept their room otherwise, and the maps get their height."""
        grid = self.figure.ci.layout
        for panel in self.panels:
            if on:
                grid.addItem(panel.columns, self.columns_row(panel), panel.col)
            else:
                grid.removeItem(panel.columns)
            panel.columns.setVisible(on)

    def columns_row(self, panel: MarginalMap) -> int:
        """The row of the figure of a map's mean per column: two below the map side by side, right below it stacked
        (place_graphs)."""
        return panel.row + (1 if self.stacked else 2)

    def draw_maps(self):
        """The dx and dy colour maps, white between the contacts, or transparent there while the SEM images are shown
        behind them (D198), at the opacity chosen."""
        transparent = self.backdrop.shown()
        for panel, image, component in self.maps:
            if self.grid_mode():  # one square per cell, the same at every zoom
                cell = self.cell.value()
                rows, cols = self.grid_mean.shape[:2]
                image.setImage(colorize(self.grid_mean[:, :, component], self.color_bar.levels(), transparent,
                                        background=255), autoLevels=False)
                image.setRect(QtCore.QRectF(*self.grid_corner_um, cols * cell, rows * cell))
            else:  # the contacts that measure this component (D217)
                has = np.isfinite(self.error_nm[:, component])
                draw_map(panel.map, image, self.position_um[has], self.error_nm[has, component],
                         self.color_bar.levels(), self.dot_um, self.devicePixelRatioF(), transparent, background=255,
                         size_px=self.symbol_size.value())
            image.setOpacity(self.backdrop.map_opacity())

    def set_line_width(self, width: int):
        """The lines of the means per row and per column, this many pixels wide (D121)."""
        colors = (style.DX, style.DY, style.DR)
        for lines, k in zip(self.map_profiles + self.arrow_profiles, (*self.components, 2)):
            for line in lines:
                line.setPen(pg.mkPen(colors[k], width=width))

    def draw_arrows(self):
        """The arrows, each coloured by its length (its error's dr) on the dr colour bar."""
        scale = self.arrow_scale.value()
        start, error = self.arrow_vectors()
        low, high = self.dr_bar.levels()
        fraction = (np.linalg.norm(error, axis=1) - low) / (high - low) if high > low else np.zeros(len(error))
        step = np.clip((fraction * ARROW_COLOURS).astype(int), 0, ARROW_COLOURS - 1)
        for k, item in enumerate(self.arrows):
            item.setData(*arrow_segments(start[step == k], error[step == k] * scale / 1000))
        self.arrow_key.setText(f"(1 nm error = {scale / 1000:g} µm on the map)")

    def open_spectrum(self, panel: MarginalMap, along: str):
        """The frequency analysis of this panel's mean per row ("rows") or per column ("columns") as shown, in a
        window of its own (D173)."""
        k = 2 if panel is self.arrow_panel else next(c for p, _, c in self.maps if p is panel)
        profile = self.magnitude if panel is self.arrow_panel else panel.name
        axis, position, mean = (1, self.row_y, self.row_mean) if along == "rows" else \
            (0, self.column_x, self.column_mean)
        has = np.isfinite(mean[:, k])  # the rows or columns that have this component (D217)
        position, mean = position[has], mean[has]
        if len(np.unique(position)) < MIN_POINTS:
            QtWidgets.QMessageBox.information(self, "Frequency analysis", "This profile has too few points for a "
                                              "spectrum.")
            return
        of = "" if self.band is None else f" of the {self.features}"  # lines or spaces only (D186)
        values = f"grid average{of}, cell {self.cell.value():g} µm" if self.grid_mode() else \
            f"every {self.features[:-1]}"
        if along == "rows" and self.min_contacts.value() > 1:  # D219
            values += f", rows over at least {self.min_contacts.text()}"
        window = SpectrumWindow(self, f"{profile} mean per {along[:-1]}", f"{self.stripes_text}, {values}", "xy"[axis],
                                position, mean[:, k], (style.DX, style.DY, style.DR)[k], image_step(self.result, axis))
        window.show()

    def graphs_of(self, panel: MarginalMap) -> list[tuple[pg.PlotItem, list, str]]:
        """(plot, items to render, name) of a panel's graphs; a map comes with its colour bar."""
        bar, profile = (self.dr_bar, self.magnitude) if panel is self.arrow_panel else (self.color_bar, panel.name)
        return [(panel.map, [panel.map, bar], f"{panel.name} map"),
                (panel.rows, [panel.rows], f"{profile} mean per row"),
                (panel.columns, [panel.columns], f"{profile} mean per column")]

    def shown_graphs(self):
        """For the image menus: the figure; the graphs of dx and dy, as laid out, without those of dr (D116); each
        graph shown (a mean per column only while ticked, D118)."""
        shown = [(plot, items, name) for panel in self.panels for plot, items, name in self.graphs_of(panel)
                 if plot.isVisible()]
        dx_dy = [plot for plot, _, name in shown if name.startswith(("dx", "dy"))]
        axes = [panel.name for panel, _, _ in self.maps]
        group = "dy map and profiles" if self.result.horizontal_ls else "dx and dy: maps, profiles, colour bar"
        return self.figure, [(group, [style.Area(dx_dy + [self.color_bar])])] + \
            [(name, items) for _, items, name in shown] + \
            [(f"{self.magnitude} colour bar", [self.dr_bar]), (f"{', '.join(axes)} colour bar", [self.color_bar])]

    def profiles(self) -> list[list[str]]:
        """Both profiles as shown, as one table: header, then per line a row (y, mask µm; mean dx, dy, dr, nm) and a
        column (x, mask µm; mean dx, dy, dr, nm), blank where one profile has fewer lines. In grid average the rows
        and columns of cells, named so."""
        row, column = ("grid row", "grid column") if self.grid_mode() else ("row", "column")
        components = (*self.components, 2)
        names = ("dx", "dy", self.magnitude)
        header = []
        for label, axis in ((row, "y"), (column, "x")):
            header.append(f"{label} {axis} (µm)")
            header.extend(f"{label} mean {names[i]} (nm)" for i in components)

        def cells(position, mean, k):
            if k >= len(position):
                return [""] * (1 + len(components))
            return [f"{position[k] / 1000:.4f}",
                    *("" if np.isnan(mean[k, i]) else f"{mean[k, i]:.4f}" for i in components)]  # blank: none (D217)
        length = max(len(self.row_y), len(self.column_x))
        return [header] + [cells(self.row_y, self.row_mean, k) + cells(self.column_x, self.column_mean, k)
                           for k in range(length)]

    def profiles_text(self, delimiter: str) -> str:
        out = io.StringIO()
        csv.writer(out, delimiter=delimiter, lineterminator="\n").writerows(self.profiles())
        return out.getvalue()

    def export_profiles(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export profiles", "profiles.csv", "CSV (*.csv)")
        if path:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:  # BOM: Excel reads the µ
                f.write(self.profiles_text(","))

    def write_map_data(self, out: TextIO, delimiter: str):
        """Write the full-resolution run in mask µm and residual nm, independent of the view controls; with areas shown,
        every contact of theirs after their own affine (D228), so that the file holds the errors the maps show."""
        writer = csv.writer(out, delimiter=delimiter, lineterminator="\n")
        writer.writerow(("x", "y", "dx", "dy"))
        positions_um = self.result.design_nm[self.data_rows] / 1000
        errors_nm = self.errors.residuals[self.data_rows]
        unmeasured_x = self.result.horizontal_ls
        writer.writerows((x, y, None if unmeasured_x or np.isnan(dx) else dx, None if np.isnan(dy) else dy)
                         for (x, y), (dx, dy) in zip(positions_um, errors_nm, strict=True))  # blank: not corrected

    def copy_map_data(self, delimiter: str):
        out = io.StringIO()
        self.write_map_data(out, delimiter)
        QtWidgets.QApplication.clipboard().setText(out.getvalue())

    def export_map_data(self, suffix: str, delimiter: str):
        dialog = QtWidgets.QFileDialog(self, "Export map data")
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
        dialog.setNameFilter(f"{suffix.upper()} (*.{suffix})")
        dialog.setDefaultSuffix(suffix)
        dialog.selectFile(f"map-data.{suffix}")
        if not dialog.exec():
            return
        path = Path(dialog.selectedFiles()[0])
        try:
            with TemporaryDirectory(dir=path.parent) as directory:
                temporary = Path(directory) / path.name
                with temporary.open("w", encoding="utf-8", newline="") as out:
                    self.write_map_data(out, delimiter)
                temporary.replace(path)
        except OSError as error:
            QtWidgets.QMessageBox.warning(self, "Export map data", f"Could not save the map data.\n{error}")


NOT_IMAGES = ("N/A: contour CSVs hold contact centres only. Area, xCD and yCD are measured on the SEM contours and "
              "the .oas outlines of an image folder.")
NEEDS_TILES = ("Measuring needs the tiles of the run in memory: restart the analysis (Analysis > Restart analysis, "
               "F5). While this tab is on, a run keeps them.")
NO_LS_CD = ("This run was saved before MaskReg measured L/S CDs: restart the analysis (Analysis > Restart analysis, "
            "F5).")


class ContactSizeTab(QtWidgets.QWidget):
    def __init__(self, result: ReleaseResult, use_opengl: bool = True, on_measure=None, stacked: bool = False,
                 on_load_images=None):
        """The Contact size tab: ROI width, Run measurement, then the maps (ContactSizeView). on_measure(roi_width_nm)
        is called by Run measurement: the app measures in the background, then calls show_sizes. Sizes measured
        before (result.contact_sizes) are shown at once. stacked: the maps one above the other (D197; set_stacked).
        on_load_images(): called by the maps' Load SEM images (D198; the app reads them, then calls set_images; None:
        that button disabled); every new view of maps gets the images loaded so far, not shown."""
        super().__init__()
        self.result, self.use_opengl, self.view, self.stacked = result, use_opengl, None, stacked
        self.images, self.on_load_images = None, on_load_images
        self.roi = QtWidgets.QDoubleSpinBox(decimals=1, maximum=1000.0, suffix=" nm")
        self.roi.setToolTip("xCD / yCD = mean of the chords, one per SEM pixel, in a band this wide through the "
                            "contact centre (0: the single chord through the centre)")
        self.run_button = QtWidgets.QPushButton("Run measurement")
        if on_measure is not None:
            self.run_button.clicked.connect(lambda: on_measure(self.roi.value()))
        self.note = QtWidgets.QLabel()
        bar = QtWidgets.QHBoxLayout()
        roi_label = QtWidgets.QLabel("ROI width:")
        for widget in (roi_label, self.roi, self.run_button):
            widget.setVisible(not result.horizontal_ls)  # an L/S run measured its CDs itself (D182)
            bar.addWidget(widget)
        bar.addWidget(self.note, stretch=1)
        self.layout_ = QtWidgets.QVBoxLayout(self)
        self.layout_.addLayout(bar)
        self.layout_.addStretch(1)  # replaced by the maps
        if result.line_space_cd is not None:
            self._show(LineSpaceCDView(result.design_nm, result.line_space_cd, result.settings.row_gap_nm, use_opengl,
                                       self.new_backdrop()))
        elif result.contact_sizes is not None:
            self.roi.setValue(result.contact_sizes.roi_width_nm)
            self.show_sizes(result.contact_sizes)
        self.update_state(busy=False)

    def new_backdrop(self) -> SEMBackdrop:
        """The SEM images controls of a new view of maps (D198), with the images loaded so far, not shown."""
        backdrop = SEMBackdrop(self.result, self.on_load_images)
        if self.images is not None:
            backdrop.set_images(self.images, show=False)
        return backdrop

    def set_images(self, images: list[tuple[np.ndarray, tuple]], show: bool):
        """The SEM images, loaded by the app (D198): kept for the views to come; the maps' box enabled, and ticked if
        this tab asked for them."""
        self.images = images
        if self.view is not None:
            self.view.backdrop.set_images(images, show)

    def update_state(self, busy: bool):
        """Run measurement only with the run's tiles in memory and nothing else running; the note says why not. And
        the maps' Load SEM images (D198)."""
        r = self.result
        if self.view is not None:
            self.view.backdrop.update_state(busy)
        self.run_button.setEnabled(r.tiles is not None and not busy)
        if r.kind != "images":
            self.note.setText(NOT_IMAGES)
        elif r.horizontal_ls:
            self.note.setText("" if self.view else NO_LS_CD)
        elif r.tiles is None:
            self.note.setText(NEEDS_TILES)
        else:
            self.note.setText("" if self.view else "Area, xCD and yCD of every contact: press Run measurement")

    def show_sizes(self, sizes: ContactSizes):
        """Replace the maps (or the empty space) by those of sizes."""
        self._show(ContactSizeView(self.result.design_nm, sizes, self.result.settings.row_gap_nm, self.use_opengl,
                                   self.stacked, self.new_backdrop()))

    def set_stacked(self, on: bool):
        """The Contact size maps side by side or one above the other (D197); the L/S CD tab has one map, across the
        figure either way."""
        self.stacked = on
        if isinstance(self.view, ContactSizeView):
            self.view.set_stacked(on)

    def _show(self, view: QtWidgets.QWidget):
        old = self.layout_.takeAt(1)
        if old.widget() is not None:
            old.widget().deleteLater()
        self.view = view
        self.layout_.addWidget(self.view, stretch=1)


class ContactSizeView(QtWidgets.QWidget):
    COLUMNS = 3  # grid columns per quantity: the map, its mean per row, its colour bar

    def __init__(self, design_nm: np.ndarray, sizes: ContactSizes, row_gap_nm: float = 10.0, use_opengl: bool = True,
                 stacked: bool = False, backdrop: SEMBackdrop | None = None):
        """design_nm: (N, 2) contact positions, mask nm; sizes: their area (nm²), xCD and yCD (nm) on the SEM and
        on the design, in the same rows; row_gap_nm: see group_rows (rows on the design y, columns on the design x).
        Per quantity a map with its mean per row on its right and its mean per column below it (hidden unless ticked,
        D189), as the Registration tab's maps (D188). stacked: the maps one above the other (D197; set_stacked).
        backdrop: the SEM images behind the maps and their controls, after Mean per column (D198; None: neither)."""
        super().__init__()
        self.sizes, self.design_nm, self.row_gap_nm, self.stacked = sizes, design_nm, row_gap_nm, stacked
        self.backdrop = backdrop
        self.origin = np.round(design_nm.mean(axis=0), -3)  # whole µm
        self.position_um = (design_nm - self.origin) / 1000
        distance, _ = cKDTree(design_nm).query(design_nm, k=2)
        self.dot_um = 0.4 * float(np.median(distance[:, 1])) / 1000  # a disk of ~0.4 x the pitch when zoomed in

        # One figure: per quantity a map with its means (MarginalMap) and its colour bar; only the maps ticked are in
        # its layout, side by side (show_maps).
        self.figure = figure(use_opengl)
        self.redraw = QtCore.QTimer(self, singleShot=True, interval=50)
        self.redraw.timeout.connect(self.draw_maps)
        self.maps = []  # (MarginalMap, image, colour bar) per quantity
        self.profiles = []  # (mean per row, mean per column) lines per quantity
        for k, (name, unit) in enumerate(QUANTITIES):
            panel = MarginalMap(self.figure.ci, 0, self.COLUMNS * k, self.origin, "", name, self.view_all)
            image = pg.ImageItem(axisOrder="row-major")
            panel.map.addItem(image)
            bar = jet_bar((0.0, 1.0), f"{name} ({unit})")
            bar.sigLevelsChanged.connect(lambda *_: self.redraw.start())
            self.figure.addItem(bar, row=0, col=self.COLUMNS * k + 2)
            panel.map.vb.sigRangeChanged.connect(lambda *_: self.redraw.start())
            panel.map.vb.sigResized.connect(lambda *_: self.redraw.start())
            for plot, items, graph in self.graphs_of(k, panel, bar):
                style.graph_actions(plot, self.figure, items, graph)
            self.maps.append((panel, image, bar))
            self.profiles.append(panel.add_profile(name, style.SIZES[k]))
        self.in_layout = []  # the quantities shown (show_maps)
        self.placed = [item for panel, _, bar in self.maps for item in (panel.map, panel.rows, bar, panel.columns)]
        link_views([panel.map for panel, _, _ in self.maps])
        self.fitted = True  # every contact in view (view_all) until the user zooms or pans a map (set_stacked)
        for panel, _, _ in self.maps:
            panel.map.vb.sigRangeChangedManually.connect(lambda *_: setattr(self, "fitted", False))

        self.show_boxes = []
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Show:"))
        for k, (name, _) in enumerate(QUANTITIES):
            box = QtWidgets.QCheckBox(name)
            box.setChecked(k == 0)  # the area at start
            box.toggled.connect(self.show_maps)
            controls.addWidget(box)
            self.show_boxes.append(box)
        controls.addWidget(QtWidgets.QLabel("   Value:"))
        self.sem_button = QtWidgets.QRadioButton("SEM")
        self.difference_button = QtWidgets.QRadioButton("SEM − design")
        self.sem_button.setChecked(True)
        self.difference_button.toggled.connect(self.set_values)
        controls.addWidget(self.sem_button)
        controls.addWidget(self.difference_button)
        self.columns_box = QtWidgets.QCheckBox("Mean per column")  # off at start, as the Registration tab's (D189)
        self.columns_box.setToolTip("Show the mean per column below each map")
        self.columns_box.toggled.connect(self.show_maps)
        controls.addWidget(QtWidgets.QLabel("  "))
        controls.addWidget(self.columns_box)
        if backdrop is not None:
            controls.addWidget(QtWidgets.QLabel("   "))
            controls.addWidget(backdrop)
            backdrop.changed.connect(self.show_images)
        controls.addStretch(1)
        for button in style.image_menus(self.shown_graphs):
            controls.addWidget(button)

        band = "one chord" if sizes.roi_width_nm == 0 else f"a {sizes.roi_width_nm:g} nm band of chords"
        self.summary = QtWidgets.QLabel("\n".join(
            [f"{len(design_nm)} contacts; xCD and yCD from {band} through the contact centre."]
            + [size_summary(name, unit, sizes.sem[:, k], sizes.design[:, k]) for k, (name, unit) in enumerate(QUANTITIES)]))
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.summary)
        layout.addLayout(controls)
        layout.addWidget(self.figure, stretch=1)
        self.show_maps()  # first: a hidden map would pass its range on while the figure is laid out
        self.view_all()
        self.set_values()

    @staticmethod
    def graphs_of(k: int, panel: MarginalMap, bar: pg.ColorBarItem) -> list:
        """(plot, its graphics items, name) of quantity k's map (with its colour bar) and means."""
        name = QUANTITIES[k][0]
        return [(panel.map, [panel.map, bar], f"{name} map"), (panel.rows, [panel.rows], f"{name} mean per row"),
                (panel.columns, [panel.columns], f"{name} mean per column")]

    def view_all(self):
        """Every map shown on every contact (its View All too: fitting its image zoomed out more every time, D114)."""
        low, high = self.position_um.min(axis=0), self.position_um.max(axis=0)
        for box, (panel, _, _) in zip(self.show_boxes, self.maps):
            if box.isChecked():
                panel.map.vb.setRange(xRange=(low[0], high[0]), yRange=(low[1], high[1]))
        self.fitted = True

    def set_stacked(self, on: bool):
        """View > Maps one above the other (D197): the maps placed again at once, nothing computed again; every
        contact in view again unless the user zoomed or panned (then the area shown is kept)."""
        self.stacked = on
        self.show_maps()
        if self.fitted:
            self.figure.ci.layout.activate()  # the maps at their new size first: View All pads for it
            self.view_all()

    def values(self, k: int) -> np.ndarray:
        """(N,) what map k shows: the SEM value, or SEM − design."""
        if self.difference_button.isChecked():
            return self.sizes.sem[:, k] - self.sizes.design[:, k]
        return self.sizes.sem[:, k]

    def set_values(self):
        """Titles and colour scales of the chosen value (SEM or SEM − design), then the means and maps drawn again."""
        difference = self.difference_button.isChecked()
        for k, ((name, unit), (panel, _, bar)) in enumerate(zip(QUANTITIES, self.maps)):
            title = f"{name}, SEM − design ({unit})" if difference else f"{name}, SEM ({unit})"
            panel.map.setTitle(title, color=style.TEXT, size=f"{style.TITLE_PT}pt", bold=True)
            bar.blockSignals(True)  # one redraw below, not one per bar
            bar.setLevels(value_levels(self.values(k)))
            bar.blockSignals(False)
        self.draw_profiles()
        self.draw_maps()

    def draw_profiles(self):
        """Each map's mean per row (group_rows on the design y) and per column (on the design x) of what it shows; a
        contact without a value is left out. The zero lines only for SEM − design (shown, they would stretch the axis
        to 0), as the L/S CD map's."""
        difference = self.difference_button.isChecked()
        for k, ((name, unit), (panel, _, _), (row_line, column_line)) in enumerate(
                zip(QUANTITIES, self.maps, self.profiles)):
            label = f"SEM − design ({unit})" if difference else f"{name} ({unit})"
            style.style_plot(panel.rows, x_label=label)
            style.style_plot(panel.columns, y_label=label)
            panel.zero.setVisible(difference)
            panel.column_zero.setVisible(difference)
            values = self.values(k)
            keep = np.isfinite(values)
            if not keep.any():
                row_line.setData([], [])
                column_line.setData([], [])
                continue
            row_y, row_mean = row_means(self.design_nm[keep, 1], values[keep], self.row_gap_nm)[:2]
            column_x, column_mean = row_means(self.design_nm[keep, 0], values[keep], self.row_gap_nm)[:2]
            row_line.setData(row_mean, (row_y - self.origin[1]) / 1000)
            column_line.setData((column_x - self.origin[0]) / 1000, column_mean)

    def show_maps(self):
        """Put the maps whose box is ticked side by side in the figure, each with its mean per row, its colour bar and,
        with Mean per column ticked, its mean per column (D189), at the centre and scale of a map shown before: its y
        range, x as wide as each map is. (Its area would not do: a map made narrower would zoom out to fit it, more at
        every change.) Stacked (D197), map j in row 2j across the figure, its graphs placed as side by side (its mean
        per column in the row right below it), showing the area asked of a map shown before (its target range: both
        ranges, which the view box widens to each map's shape, so a whole field stays whole and nothing grows from
        change to change). The other graphs are taken out of the layout, which kept their room otherwise (D118)."""
        visible = [panel.map for panel, _, _ in self.maps if panel.map.isVisible()]
        shown_before = (visible[0] if visible else self.maps[0][0].map).vb
        (x0, x1), (y0, y1) = shown_before.viewRange()
        asked = shown_before.targetRange()
        grid = self.figure.ci.layout
        for item in self.placed:
            grid.removeItem(item)
            item.setVisible(False)
        self.in_layout = [k for k, box in enumerate(self.show_boxes) if box.isChecked()]
        self.placed = []
        for j, k in enumerate(self.in_layout):
            panel, _, bar = self.maps[k]
            row, col = (2 * j, 0) if self.stacked else (0, self.COLUMNS * j)
            places = [(panel.map, row, col), (panel.rows, row, col + 1), (bar, row, col + 2)]
            if self.columns_box.isChecked():
                places.append((panel.columns, row + (1 if self.stacked else 2), col))
            for item, place_row, column in places:
                grid.addItem(item, place_row, column)
                item.setVisible(True)
                self.placed.append(item)
        across = 1 if self.stacked else len(self.in_layout)  # maps in a row of the figure
        for column in range(self.COLUMNS * len(self.maps)):  # empty columns take no room
            used = column < self.COLUMNS * across
            grid.setColumnStretchFactor(column, (4, 1, 0)[column % self.COLUMNS] if used else 0)
        # More maps than the window holds widen the figure past it (as any figure too narrow for its graphs); with
        # fewer, it is fitted to the window again, which pyqtgraph does only on a resize.
        self.figure.ci.setGeometry(self.figure.range)
        if self.stacked:  # the area asked of the map shown before (D197)
            x_range, y_range = asked
        else:
            # The x range asked for is narrower than any map: with equal x and y scales the view box widens it to the
            # map, now and once the layout has settled, so y holds (as the Registration tab's fit, D117).
            centre = (x0 + x1) / 2
            x_range, y_range = (centre - self.dot_um, centre + self.dot_um), (y0, y1)
        for k in self.in_layout:
            self.maps[k][0].map.vb.setRange(xRange=x_range, yRange=y_range, padding=0)
        if self.backdrop is not None:  # a map shown for the first time gets its images (D198)
            self.backdrop.show_in([self.maps[k][0].map for k in self.in_layout], self.origin)
        self.redraw.start()

    def show_images(self):
        """The SEM images behind the maps shown or not (D198), then the maps drawn again (draw_maps)."""
        self.backdrop.show_in([self.maps[k][0].map for k in self.in_layout], self.origin)
        self.draw_maps()

    def draw_maps(self):
        """The maps shown, white between the contacts, or transparent there while the SEM images are shown behind them
        (D198), at the opacity chosen."""
        transparent = self.backdrop is not None and self.backdrop.shown()
        opacity = 1.0 if self.backdrop is None else self.backdrop.map_opacity()
        for k, (box, (panel, image, bar)) in enumerate(zip(self.show_boxes, self.maps)):
            if box.isChecked():  # a hidden map is drawn when it is shown
                draw_map(panel.map, image, self.position_um, self.values(k), bar.levels(), self.dot_um,
                         self.devicePixelRatioF(), transparent, background=255)
                image.setOpacity(opacity)

    def shown_graphs(self):
        """For the image menus: the figure and the graphs shown, each map with its colour bar, then its means (the
        mean per column only while shown)."""
        graphs = []
        for k in self.in_layout:
            panel, _, bar = self.maps[k]
            graphs += [(name, items) for plot, items, name in self.graphs_of(k, panel, bar) if plot in self.placed]
        return self.figure, graphs


# The L/S CD map's Show choices: (label, map title, the band shown; None = both)
SHOW_BANDS = (("Lines and spaces", "Line and space CD", None), ("Lines", "Line CD", horizontal_ls.LINE),
              ("Spaces", "Space CD", horizontal_ls.SPACE))
# What the Registration tab of a horizontal L/S run counts, by the band shown (D186)
SHOWN_FEATURES = {None: "L/S centres", horizontal_ls.LINE: "line centres", horizontal_ls.SPACE: "space centres"}


class LineSpaceCDView(QtWidgets.QWidget):
    def __init__(self, design_nm: np.ndarray, cds: horizontal_ls.LineSpaceCD, row_gap_nm: float = 10.0,
                 use_opengl: bool = True, backdrop: SEMBackdrop | None = None):
        """design_nm: (N, 2) L/S centres, mask nm; cds: their CDs on the SEM and the design and their band (line or
        space), in the same rows; row_gap_nm: see group_rows. One map of the lines and spaces, or of one of them
        (D182), with the SEM edge where Edge puts it (horizontal_ls.EDGES, D183), and its mean per row on its right,
        of the lines and of the spaces shown, each a line of its own (D184). backdrop: the SEM images behind the map
        and their controls, after Value (D198; None: neither)."""
        super().__init__()
        self.cds, self.design_y, self.row_gap_nm = cds, design_nm[:, 1], row_gap_nm
        self.backdrop = backdrop
        self.origin = np.round(design_nm.mean(axis=0), -3)  # whole µm
        self.position_um = (design_nm - self.origin) / 1000
        distance, _ = cKDTree(design_nm).query(design_nm, k=2)
        self.dot_um = 0.4 * float(np.median(distance[:, 1])) / 1000  # as the contact maps

        self.figure = figure(use_opengl)
        self.redraw = QtCore.QTimer(self, singleShot=True, interval=50)
        self.redraw.timeout.connect(self.draw_map)
        # The map with its mean per row on its right, as in the Registration tab; no mean per column (D184).
        self.panel = MarginalMap(self.figure.ci, 0, 0, self.origin, "", "CD", self.view_all)
        self.figure.ci.layout.removeItem(self.panel.columns)
        self.panel.columns.setVisible(False)
        self.plot, self.rows = self.panel.map, self.panel.rows
        self.image = pg.ImageItem(axisOrder="row-major")
        self.plot.addItem(self.image)
        self.bar = jet_bar((0.0, 1.0), "CD (nm)")
        self.bar.sigLevelsChanged.connect(lambda *_: self.redraw.start())
        self.figure.addItem(self.bar, row=0, col=2)
        self.plot.vb.sigRangeChanged.connect(lambda *_: self.redraw.start())
        self.plot.vb.sigResized.connect(lambda *_: self.redraw.start())
        self.legend = style.legend(self.rows)
        self.profiles = {band: self.rows.plot(pen=pg.mkPen(color, width=2)) for band, color
                         in ((horizontal_ls.LINE, style.LINE_CD), (horizontal_ls.SPACE, style.SPACE_CD))}
        style.graph_actions(self.plot, self.figure, [self.plot, self.bar], "CD map")
        style.graph_actions(self.rows, self.figure, [self.rows], "CD mean per row")

        self.show_band = QtWidgets.QComboBox()
        self.show_band.addItems([label for label, _, _ in SHOW_BANDS])
        self.show_band.currentIndexChanged.connect(self.set_values)
        self.edge = QtWidgets.QComboBox()  # where the edge is in each white band (D183)
        for k, (name, what) in enumerate(horizontal_ls.EDGES):
            self.edge.addItem(name)
            self.edge.setItemData(k, what, QtCore.Qt.ItemDataRole.ToolTipRole)
        self.edge.setToolTip("Where the edge is in each white band; each choice explains itself in its tooltip")
        self.edge.currentIndexChanged.connect(self.set_values)
        self.sem_button = QtWidgets.QRadioButton("SEM")
        self.difference_button = QtWidgets.QRadioButton("SEM − design")
        self.sem_button.setChecked(True)
        self.difference_button.toggled.connect(self.set_values)
        controls = QtWidgets.QHBoxLayout()
        for widget in (QtWidgets.QLabel("Show:"), self.show_band, QtWidgets.QLabel("   Edge:"), self.edge,
                       QtWidgets.QLabel("   Value:"), self.sem_button, self.difference_button):
            controls.addWidget(widget)
        if backdrop is not None:
            controls.addWidget(QtWidgets.QLabel("   "))
            controls.addWidget(backdrop)
            backdrop.changed.connect(self.show_images)
        controls.addStretch(1)
        graphs = [("CD map", [self.plot, self.bar]), ("CD mean per row", [self.rows])]
        for button in style.image_menus(lambda: (self.figure, graphs)):
            controls.addWidget(button)

        self.summary = QtWidgets.QLabel()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.summary)
        layout.addLayout(controls)
        layout.addWidget(self.figure, stretch=1)
        self.view_all()
        self.set_values()

    def view_all(self):
        """The map on every centre (its View All too: fitting its image zoomed out more every time, D114)."""
        low, high = self.position_um.min(axis=0), self.position_um.max(axis=0)
        self.plot.vb.setRange(xRange=(low[0], high[0]), yRange=(low[1], high[1]))

    def summary_text(self) -> str:
        """The counts, then for lines and for spaces the SEM, design and SEM − design CDs at the chosen edge."""
        band, sem = self.cds.band, self.cds.sem[:, self.edge.currentIndex()]
        unknown = int((band == horizontal_ls.NOT_KNOWN).sum())
        return "\n".join([
            f"{len(band)} L/S centres, {(band == horizontal_ls.LINE).sum()} on lines and "
            f"{(band == horizontal_ls.SPACE).sum()} on spaces (the drawn design bands are the spaces)"
            + (f", {unknown} not known as either (shown with both only)" if unknown else "")
            + ". CD = the band's mean thickness across its tenth of the image."]
            + [size_summary(title, "nm", sem[band == shown], self.cds.design[band == shown], "centre(s)")
               for _, title, shown in SHOW_BANDS[1:]])

    def shown(self) -> np.ndarray:
        """(N,) bool: the centres of the band chosen in Show (every centre with both)."""
        band = SHOW_BANDS[self.show_band.currentIndex()][2]
        return np.ones(len(self.cds.band), bool) if band is None else self.cds.band == band

    def values(self) -> np.ndarray:
        """(N,) the SEM CD at the chosen edge, or SEM − design."""
        sem = self.cds.sem[:, self.edge.currentIndex()]
        return sem - self.cds.design if self.difference_button.isChecked() else sem

    def set_values(self):
        """Title, summary and colour scale of what is shown (band, edge, SEM or SEM − design), then the map drawn
        again."""
        self.summary.setText(self.summary_text())
        title = SHOW_BANDS[self.show_band.currentIndex()][1]
        value = "SEM − design" if self.difference_button.isChecked() else "SEM"
        edge = horizontal_ls.EDGES[self.edge.currentIndex()][0].lower()
        self.plot.setTitle(f"{title}, {value} (nm), {edge}", color=style.TEXT, size=f"{style.TITLE_PT}pt", bold=True)
        self.bar.blockSignals(True)  # one redraw below
        self.bar.setLevels(value_levels(self.values()[self.shown()]))
        self.bar.blockSignals(False)
        self.draw_profiles()
        self.draw_map()

    def draw_profiles(self):
        """The mean per row (group_rows on the design y) of the lines and of the spaces shown, each a line named in
        the legend; a centre without a value is left out of its row, a centre known as neither out of both. The zero
        line only for SEM − design (shown, it would stretch the CD axis to 0)."""
        difference = self.difference_button.isChecked()
        style.style_plot(self.rows, x_label="SEM − design (nm)" if difference else "CD (nm)")
        self.panel.zero.setVisible(difference)
        values, shown = self.values(), self.shown()
        self.legend.clear()
        for _, title, band in SHOW_BANDS[1:]:
            keep = (self.cds.band == band) & shown & np.isfinite(values)
            y, mean = row_means(self.design_y[keep], values[keep], self.row_gap_nm)[:2] if keep.any() else ([], [])
            self.profiles[band].setData(mean, (np.asarray(y) - self.origin[1]) / 1000)
            if (self.cds.band[shown] == band).any():
                self.legend.addItem(self.profiles[band], title)

    def show_images(self):
        """The SEM images behind the map or not (D198), then the map drawn again (draw_map)."""
        self.backdrop.show_in([self.plot], self.origin)
        self.draw_map()

    def draw_map(self):
        """The map, white between the centres, or transparent there while the SEM images are shown behind it (D198),
        at the opacity chosen."""
        shown = self.shown()
        transparent = self.backdrop is not None and self.backdrop.shown()
        draw_map(self.plot, self.image, self.position_um[shown], self.values()[shown], self.bar.levels(),
                 self.dot_um, self.devicePixelRatioF(), transparent, background=255)
        self.image.setOpacity(1.0 if self.backdrop is None else self.backdrop.map_opacity())
