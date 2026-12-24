"""The Align by hand window of the Stitching tab (docs/SPEC.md D196): one image's contacts over its neighbours' as the
stitching placed them (and the SEM images, once loaded), the image moved by a drag, by the arrow keys in steps of
ARROW_STEP_NM, or to one of the positions where its contacts pair with its neighbours' (pairing_positions, as the
placement finds them, over a search of SEARCH_SPACINGS contact spacings around its stage position). A line per
neighbour says how many of the contacts the two should see of each other pair up there (pipeline.seen_pairs, as the
stitching counts them): information, not a verdict, since on a repeating pattern every whole-pitch position pairs up
fully. OK gives the pin (pin()); the app keeps it and restarts the analysis from the stitching.

The pin's offset is where the next stitching starts the image, from its stage position: the position chosen here
relative to its placed neighbours, with how far the stitching moved them from where it started them taken off
(their mean, `base`), so that it starts where it was put against them."""

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from affine_ransac.overlap import overlap_box, points_in_box
from affine_ransac.pipeline import PAIRING_GATE, contact_spacing, placement_options, seen_pairs
from affine_ransac.release import style
from affine_ransac.release.analysis import ReleaseResult, measurement_order, pin_sources_in
from affine_ransac.release.pins import Pin, offset_text, pin_offsets
from affine_ransac.release.views import direction, mask_plot, rectangles_item, tile_image_item
from affine_ransac.view_points import box_outlines, tile_rectangles

HINT = ("Drag the image, press the arrow keys or click a position in the list until its holes and the pattern's edges "
        "lie on its neighbours'. On a repeating pattern every whole-pitch position pairs up fully: the counts inform, "
        "your eye decides.")
ARROW_STEP_NM = 1.0  # an arrow key moves the image this far
# the positions listed lie up to this many contact spacings from its stage position (plus how far the stitching or its
# pin put it from there): a few pitches of an array, more than a stage error the stitching gets wrong
SEARCH_SPACINGS = 3.0


class DragBox(pg.ViewBox):
    """A view box where a left drag moves the image instead of panning: dragged(start, now, finish) with the drag's
    first and current points in data units (nm from the origin) at every step; the other buttons as pyqtgraph's."""

    def __init__(self, dragged):
        super().__init__()
        self.dragged = dragged

    def mouseDragEvent(self, event, axis=None):
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mouseDragEvent(event, axis)
            return
        event.accept()
        start, now = self.mapSceneToView(event.buttonDownScenePos()), self.mapSceneToView(event.scenePos())
        self.dragged(np.array([start.x(), start.y()]), np.array([now.x(), now.y()]), event.isFinish())


def pairing_positions(points: list[np.ndarray], centers: np.ndarray, sizes: np.ndarray, corrections: np.ndarray,
                      k: int, placed: list[int], base: np.ndarray, search_nm: float, gate: float,
                      min_matched: int) -> list[tuple[np.ndarray, int, int]]:
    """The positions of tile k at which its contacts pair with those of its placed neighbours (at their corrections),
    as the placement finds them (pipeline.placement_options with every candidate shift, by_fit: candidate_shifts up to
    search_nm around its stage position, each refined until it settles; those pairing min_matched contacts and
    MIN_AGREEMENT of those they should see). Each as (offset from its stage position among them, i.e. its correction
    less `base`; the pairs; the contacts they should see), nearest the stage position first, one per position
    (closer than the gate: the same). points: per tile at the stage positions, nm."""
    if not placed:
        return []
    shared = {}  # as the placement takes them: the contacts of each side in the overlap box, grown by the gate
    for o in placed:
        box = overlap_box(centers[k], sizes[k], centers[o], sizes[o])
        shared[k, o] = points_in_box(points[k], box, margin=gate)
        shared[o, k] = points_in_box(points[o], box, margin=gate)
    at_stage = corrections.copy()
    at_stage[k] = base  # the search starts from its stage position among its neighbours
    options = placement_options(points, at_stage, placed, k, shared, search_nm, gate, min_matched, by_fit=True)
    found = []
    for option in sorted(options, key=lambda f: np.linalg.norm(f.correction - base)):
        offset = option.correction - base
        if all(np.linalg.norm(offset - other) >= gate for other, _, _ in found):
            found.append((offset, option.pairs, option.seen))
    return found


class AlignDialog(QtWidgets.QDialog):
    def __init__(self, result: ReleaseResult, tile: int, images: list | None = None, parent=None):
        """result: the run shown; tile: the image to align; images: the SEM images loaded (per tile (image, shape of
        the full image), the Stitching tab's), None if not loaded."""
        super().__init__(parent)
        r, k = result, tile
        self.result, self.tile = r, k
        self.setWindowTitle(f"Align by hand: {r.tile_ids[k]}")
        self.resize(1300, 850)
        self.points, self.corrections = r.sem_points, r.stitch.corrections
        neighbours = [o for o in range(len(r.centers)) if o != k
                      and overlap_box(r.centers[k], r.sizes[k], r.centers[o], r.sizes[o]) is not None]
        self.placed = [o for o in neighbours if np.isfinite(self.corrections[o]).all()]
        unplaced = [o for o in neighbours if o not in self.placed]
        started = pin_offsets(r.pins, pin_sources_in(r))  # where the run's stitching started each image
        # how far the stitching moved its neighbours from where it started them: the frame the offset is told in
        self.base = (np.mean([self.corrections[o] - started[o] for o in self.placed], axis=0) if self.placed
                     else np.zeros(2))
        stitched = self.corrections[k]
        self.stitched = stitched - self.base if np.isfinite(stitched).all() else None  # where the stitching put it
        self.offset = (self.stitched if self.stitched is not None else started[k]).copy()
        # the stitching's gate, from the contact spacing of the image and its neighbours (pipeline: of every image)
        self.spacing = contact_spacing([self.points[o] for o in [k] + neighbours])
        self.gate = PAIRING_GATE * self.spacing
        self.origin = np.round(r.centers[k], -3)  # whole µm, as the tabs
        self.drag_start = None  # the offset when the drag in hand began

        self.box = DragBox(self.dragged)
        self.plot = mask_plot(self.origin, "", 1.0, self.box)
        shown = self.placed
        boxes = tile_rectangles(r.centers[shown] + self.corrections[shown] - self.origin, r.sizes[shown])
        x, y = box_outlines(boxes)
        self.plot.plot(x, y, pen=pg.mkPen(style.TILES, width=1), connect="finite")
        theirs = np.concatenate([self.points[o] + self.corrections[o] for o in shown] or [np.empty((0, 2))])
        self.plot.plot(theirs[:, 0] - self.origin[0], theirs[:, 1] - self.origin[1], pen=None, symbol="o",
                       symbolSize=6, symbolPen=None, symbolBrush=style.SEM)
        self.outline = rectangles_item(tile_rectangles(r.centers[[k]] + self.base - self.origin, r.sizes[[k]]),
                                       pg.mkPen("k", width=2), pg.mkBrush(None))
        self.plot.addItem(self.outline)
        self.mine = self.plot.plot(pen=None, symbol="o", symbolSize=12, symbolBrush=pg.mkBrush(None),
                                   symbolPen=pg.mkPen("k", width=1.5))
        self.image_item = None
        if images is not None:  # theirs where the stitching put them, its own over them, half transparent
            for o in shown:
                image, full_shape = images[o]
                self.plot.addItem(tile_image_item(image, r.centers[o] + self.corrections[o] - self.origin,
                                                  r.sizes[o][0], full_shape))
            image, full_shape = images[k]
            self.image_item = tile_image_item(image, r.centers[k] + self.base - self.origin, r.sizes[k][0], full_shape)
            self.image_item.setZValue(-9)
            self.image_item.setOpacity(0.5)
            self.plot.addItem(self.image_item)
        graphics = pg.GraphicsLayoutWidget()
        graphics.setBackground("w")
        graphics.addItem(self.plot)

        self.offset_label = QtWidgets.QLabel()
        self.counts = QtWidgets.QLabel()  # a line per placed neighbour, updated as the image moves
        self.counts.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.list = QtWidgets.QListWidget()
        self.list.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)  # the arrow keys move the image
        self.positions = []  # per row of the list, its offset
        self.list.itemClicked.connect(lambda item: self.move_to(self.positions[self.list.row(item)]))
        self.fill_list(r)
        order = measurement_order([Path(p).stem for p in r.image_paths])
        after = int(((r.stripe == r.stripe[k]) & (order > order[k])).sum())
        self.this_image = QtWidgets.QRadioButton("This image")
        self.rest_of_stripe = QtWidgets.QRadioButton(f"This image and the rest of its stripe ({after} image"
                                                     f"{'' if after == 1 else 's'} measured after it)")
        own = [p for p in r.pins if p.image == Path(r.image_paths[k]).name]
        (self.rest_of_stripe if own and own[0].rest_of_stripe else self.this_image).setChecked(True)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok |
                                             QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.shortcuts = []
        for key, step in ((QtCore.Qt.Key.Key_Left, (-1, 0)), (QtCore.Qt.Key.Key_Right, (1, 0)),
                          (QtCore.Qt.Key.Key_Up, (0, 1)), (QtCore.Qt.Key.Key_Down, (0, -1))):  # y up, as the plot
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            shortcut.activated.connect(lambda step=step: self.nudge(*step))
            self.shortcuts.append(shortcut)

        side = QtWidgets.QVBoxLayout()
        side.addWidget(QtWidgets.QLabel("Positions where its contacts pair with its neighbours':"))
        side.addWidget(self.list, stretch=1)
        side.addWidget(self.offset_label)
        side.addWidget(QtWidgets.QLabel("Its neighbours, where the stitching placed them:"))
        side.addWidget(self.counts)
        if unplaced:
            side.addWidget(QtWidgets.QLabel("Not stitched, not shown: " + ", ".join(r.tile_ids[o] for o in unplaced),
                                            textFormat=QtCore.Qt.TextFormat.PlainText))
        side.addWidget(QtWidgets.QLabel("The pin covers:"))
        side.addWidget(self.this_image)
        side.addWidget(self.rest_of_stripe)
        side.addWidget(buttons)
        body = QtWidgets.QHBoxLayout()
        body.addWidget(graphics, stretch=3)
        body.addLayout(side, stretch=2)
        hint = QtWidgets.QLabel(HINT)
        hint.setWordWrap(True)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(hint)
        layout.addLayout(body, stretch=1)
        self.move_to(self.offset)
        self.plot.autoRange()

    def fill_list(self, r: ReleaseResult):
        """The positions where its contacts pair with its neighbours' (pairing_positions), the stage position and
        where the stitching put it named in words, each a position of its own if it is not one of them."""
        search = SEARCH_SPACINGS * self.spacing + np.linalg.norm(self.offset)
        found = [(offset, f"pairs up: {pairs} of {seen}") for offset, pairs, seen in pairing_positions(
            self.points, r.centers, r.sizes, self.corrections, self.tile, self.placed, self.base, search, self.gate,
            r.settings.min_matched)]
        notes = [""] * len(found)
        for name, offset in (("the stage position", np.zeros(2)), ("where the stitching put it", self.stitched)):
            if offset is None:
                continue
            near = [n for n, (other, _) in enumerate(found) if np.linalg.norm(other - offset) < self.gate]
            if not near:
                pairs, seen = self.pair_total(offset)
                found.append((offset, f"pairs up: {pairs} of {seen}"))
                notes.append("")
                near = [len(found) - 1]
            notes[near[0]] += f", {name}"
        for n in sorted(range(len(found)), key=lambda n: np.linalg.norm(found[n][0])):  # nearest the stage first
            offset, counts = found[n]
            self.positions.append(np.asarray(offset, dtype=float))
            self.list.addItem(f"{offset_text(offset)}   {counts}{notes[n]}")

    def pair_counts(self, offset) -> list[tuple[int, int]]:
        """Per placed neighbour, how many of the contacts the two should see of each other pair up with the image at
        this offset, and how many that is (pipeline.seen_pairs within the stitching's gate)."""
        mine = self.points[self.tile] + self.base + offset
        counts = []
        for o in self.placed:
            seen, paired, _ = seen_pairs(self.points[o] + self.corrections[o], mine, self.gate)
            counts.append((len(paired), seen))
        return counts

    def pair_total(self, offset) -> tuple[int, int]:
        counts = self.pair_counts(offset)
        return sum(c[0] for c in counts), sum(c[1] for c in counts)

    def move_to(self, offset):
        """Put the image at this offset from its stage position (among its neighbours): its contacts, outline and SEM
        image, the offset in words, the count of each neighbour; the list's position there, if one is, selected."""
        self.offset = np.asarray(offset, dtype=float).copy()
        r, k = self.result, self.tile
        mine = self.points[k] + self.base + self.offset - self.origin
        self.mine.setData(mine[:, 0], mine[:, 1])
        self.outline.setPos(*self.offset)
        if self.image_item is not None:
            self.image_item.setPos(*self.offset)
        self.offset_label.setText(f"Offset from its stage position: {offset_text(self.offset)}")
        self.counts.setText("\n".join(
            f"{r.tile_ids[o]} ({direction(r.centers[o] - r.centers[k])}): pairs up: {paired} of {seen}"
            for o, (paired, seen) in zip(self.placed, self.pair_counts(self.offset))) or "No neighbour is stitched")
        rows = [row for row, position in enumerate(self.positions) if np.linalg.norm(position - self.offset) < 0.01]
        self.list.setCurrentRow(rows[0] if rows else -1)
        if not rows:
            self.list.clearSelection()

    def nudge(self, dx: int, dy: int):
        """An arrow key: the image moved by ARROW_STEP_NM along x or y."""
        self.move_to(self.offset + ARROW_STEP_NM * np.array([dx, dy], dtype=float))

    def dragged(self, start, now, finish: bool):
        """A left drag on the plot moves the image with the mouse."""
        if self.drag_start is None:
            self.drag_start = self.offset.copy()
        self.move_to(self.drag_start + (now - start))
        if finish:
            self.drag_start = None

    def pin(self) -> Pin:
        """The pin of the position chosen and the scope ticked."""
        return Pin(Path(self.result.image_paths[self.tile]).name, (float(self.offset[0]), float(self.offset[1])),
                   self.rest_of_stripe.isChecked())
