"""The Areas window of the Registration tab (docs/SPEC.md D190, D229): the run's SEM images and their outlines, over
which the user draws areas (Draw area, then a drag), moves them, resizes them by a corner, renames them in the list and
deletes them, and saves them to an areas file or loads one (which replaces the list). OK hands them to the Registration
tab, which calibrates those ticked on their own (D228); Cancel leaves them as they were."""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from affine_ransac.release import style
from affine_ransac.release.analysis import ReleaseResult
from affine_ransac.release.areas import Area, area_between, read_areas, write_areas
from affine_ransac.release.image_layer import ImageLayer
from affine_ransac.release.views import mask_plot, placed_image_item, placed_outlines, tile_placements

HINT = ("Click Draw area, then drag a rectangle over the images. Click an area to select it (its name shows), drag "
        "it to move it, a corner to resize it. Double-click a name in the list to rename it.")
NAME, CONTACTS, X_RANGE, Y_RANGE = range(4)  # the list's columns


class DrawBox(pg.ViewBox):
    """A view box where, while `drawing` is on, a left drag draws a rectangle instead of panning: drawn(a, b) gets
    its two corners (x, y in data units) when the button is let go."""

    def __init__(self, drawn):
        super().__init__()
        self.drawing, self.drawn = False, drawn
        self.rubber = QtWidgets.QGraphicsRectItem()  # the rectangle while it is dragged
        self.rubber.setPen(pg.mkPen(style.AREA_SELECTED, width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        self.rubber.hide()
        self.addItem(self.rubber, ignoreBounds=True)

    def mouseDragEvent(self, event, axis=None):
        if not self.drawing or event.button() != QtCore.Qt.MouseButton.LeftButton:
            super().mouseDragEvent(event, axis)
            return
        event.accept()
        start, now = self.mapSceneToView(event.buttonDownScenePos()), self.mapSceneToView(event.scenePos())
        if event.isFinish():
            self.rubber.hide()
            self.drawn((start.x(), start.y()), (now.x(), now.y()))
        else:
            self.rubber.setRect(QtCore.QRectF(start, now).normalized())
            self.rubber.show()


class AreasDialog(QtWidgets.QDialog):
    def __init__(self, result: ReleaseResult, parent=None, images: list | None = None):
        """images: the run's SEM images where the app has them (analysis.read_display_images); None: read here, for the
        app to take afterwards (self.sem.all_images)."""
        super().__init__(parent)
        self.setWindowTitle("Areas")
        self.resize(1400, 800)
        self.design_nm = result.design_nm  # a contact is in an area if its design position is
        self.origin = np.round(result.design_nm.mean(axis=0), -3)  # whole µm, as the tabs
        self.rois, self.labels = [], []  # per area (a row of the list): its rectangle and its name on the plot

        self.box = DrawBox(self.add_drawn)
        self.plot = mask_plot(self.origin, "", 1000, self.box)
        placements = tile_placements(result, self.origin)  # where the contacts' design positions lie, as the areas
        x, y = placed_outlines(result, self.origin, placements)
        self.plot.plot(x, y, pen=pg.mkPen(style.TILES, width=1), connect="finite")
        self.sem = ImageLayer(self.plot, result.image_paths,
                              lambda k, image, full_shape: None if placements[k] is None else
                              placed_image_item(result, k, image, full_shape, self.origin, placements[k]), images)
        self.finished.connect(self.sem.stop)
        graphics = pg.GraphicsLayoutWidget()
        graphics.setBackground("w")
        graphics.addItem(self.plot)

        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Name", "Contacts", "x (µm)", "y (µm)"])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self.highlight)
        self.table.itemChanged.connect(self.renamed)
        self.draw_button = QtWidgets.QPushButton("Draw area", checkable=True)
        self.draw_button.setToolTip("Drag a rectangle over the images to add an area (a drag pans the view again "
                                    "once it is drawn)")
        self.draw_button.toggled.connect(lambda on: setattr(self.box, "drawing", on))
        delete = QtWidgets.QPushButton("Delete")
        delete.setToolTip("Delete the areas selected in the list")
        delete.clicked.connect(self.delete_selected)
        save, load = QtWidgets.QPushButton("Save areas..."), QtWidgets.QPushButton("Load areas...")
        save.setToolTip("Save the areas to a file, for the next dataset of the same layout (mask coordinates)")
        load.setToolTip("Load the areas of a file in place of those in the list")
        save.clicked.connect(self.save)
        load.clicked.connect(self.load)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok |
                                             QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        side = QtWidgets.QVBoxLayout()
        side.addWidget(self.table, stretch=1)
        for row in ((self.draw_button, delete), (save, load)):
            line = QtWidgets.QHBoxLayout()
            for button in row:
                line.addWidget(button)
            side.addLayout(line)
        side.addWidget(buttons)
        body = QtWidgets.QHBoxLayout()
        body.addWidget(graphics, stretch=3)
        body.addLayout(side, stretch=2)
        hint = QtWidgets.QLabel(HINT)
        hint.setWordWrap(True)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(hint, stretch=1)
        top.addWidget(self.sem)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(body, stretch=1)

        for area in result.areas:
            self.add(area)
        self.plot.autoRange()

    # --- the areas ---------------------------------------------------------------------------------
    def areas(self) -> list[Area]:
        """The areas in the list's order, mask nm."""
        return [self.area_of(row) for row in range(len(self.rois))]

    def area_of(self, row: int) -> Area:
        roi = self.rois[row]
        low = self.origin + np.array([roi.pos().x(), roi.pos().y()]) * 1000
        high = low + np.array([roi.size().x(), roi.size().y()]) * 1000
        return area_between(self.table.item(row, NAME).text(), low, high)

    def add(self, area: Area):
        """A rectangle on the plot and a row in the list."""
        low = (np.array([area.x_nm[0], area.y_nm[0]]) - self.origin) / 1000
        size = np.array([area.x_nm[1] - area.x_nm[0], area.y_nm[1] - area.y_nm[0]]) / 1000
        roi = pg.RectROI(low, size, pen=pg.mkPen(style.AREA, width=2), rotatable=False)
        for corner, anchor in (([0, 0], [1, 1]), ([1, 0], [0, 1]), ([0, 1], [1, 0])):  # [1, 1] has one already
            roi.addScaleHandle(corner, anchor)
        roi.setAcceptedMouseButtons(QtCore.Qt.MouseButton.LeftButton)
        roi.sigClicked.connect(lambda r, *_: self.table.selectRow(self.rois.index(r)))
        roi.sigRegionChanged.connect(self.place_label)
        roi.sigRegionChangeFinished.connect(lambda r: self.fill_row(self.rois.index(r)))
        label = pg.TextItem(area.name, color=style.AREA_SELECTED, anchor=(0, 1), fill="#ffffffd0")  # over the images
        label.hide()  # shown while the area is selected (highlight)
        self.plot.addItem(roi)
        self.plot.addItem(label)
        self.rois.append(roi)
        self.labels.append(label)
        self.table.blockSignals(True)
        self.table.insertRow(self.table.rowCount())
        self.table.setItem(len(self.rois) - 1, NAME, QtWidgets.QTableWidgetItem(area.name))
        self.table.blockSignals(False)
        self.place_label(roi)
        self.fill_row(len(self.rois) - 1)

    def add_drawn(self, corner_a, corner_b):
        """An area from a rectangle drawn (data units), named Area <n>; drawing ends. A click (no size) adds none."""
        self.draw_button.setChecked(False)
        a, b = np.array(corner_a), np.array(corner_b)
        if np.any(np.abs(a - b) * 1000 < 1.0):
            return
        names = {self.table.item(row, NAME).text() for row in range(self.table.rowCount())}
        name = next(f"Area {k}" for k in range(1, len(names) + 2) if f"Area {k}" not in names)
        self.add(area_between(name, self.origin + a * 1000, self.origin + b * 1000))
        self.table.selectRow(len(self.rois) - 1)

    def place_label(self, roi):
        """The area's name at its top-left corner."""
        self.labels[self.rois.index(roi)].setPos(roi.pos().x(), roi.pos().y() + roi.size().y())

    def fill_row(self, row: int):
        """The list's row of an area: its contacts and its x and y range, µm."""
        area = self.area_of(row)
        texts = {CONTACTS: str(int(area.contains(self.design_nm).sum())),
                 X_RANGE: f"{area.x_nm[0] / 1000:.2f} to {area.x_nm[1] / 1000:.2f}",
                 Y_RANGE: f"{area.y_nm[0] / 1000:.2f} to {area.y_nm[1] / 1000:.2f}"}
        self.table.blockSignals(True)
        for column, text in texts.items():
            item = QtWidgets.QTableWidgetItem(text)
            item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, column, item)
        self.table.blockSignals(False)

    def renamed(self, item: QtWidgets.QTableWidgetItem):
        """A name edited in the list: on the plot too (an empty name keeps the one before)."""
        if item.column() != NAME:
            return
        label = self.labels[item.row()]
        if not item.text().strip():
            self.table.blockSignals(True)
            item.setText(label.textItem.toPlainText())
            self.table.blockSignals(False)
            return
        label.setText(item.text().strip())

    def highlight(self):
        """The areas selected in the list drawn thicker, in the selection's colour, with their names (only theirs:
        the areas of a frame share corners, where names would lie on each other)."""
        selected = {index.row() for index in self.table.selectionModel().selectedRows()}
        for row, roi in enumerate(self.rois):
            roi.setPen(pg.mkPen(style.AREA_SELECTED, width=3) if row in selected else pg.mkPen(style.AREA, width=2))
            self.labels[row].setVisible(row in selected)

    def delete_selected(self):
        for row in sorted((index.row() for index in self.table.selectionModel().selectedRows()), reverse=True):
            self.remove(row)

    def remove(self, row: int):
        self.plot.removeItem(self.rois.pop(row))
        self.plot.removeItem(self.labels.pop(row))
        self.table.removeRow(row)

    # --- areas files -------------------------------------------------------------------------------
    def save(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save areas", "areas.json", "Areas (*.json)")
        if path:
            write_areas(path, self.areas())

    def load(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load areas", "", "Areas (*.json)")
        if path:
            self.load_file(path)

    def load_file(self, path):
        """The areas of the file in place of those in the list; a file that is not one: a message, the list kept."""
        try:
            areas = read_areas(path)
        except (OSError, ValueError) as error:
            QtWidgets.QMessageBox.warning(self, "Areas", f"The areas could not be loaded: {error}")
            return
        while self.rois:
            self.remove(len(self.rois) - 1)
        for area in areas:
            self.add(area)
