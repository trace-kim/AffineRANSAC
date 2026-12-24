"""The Test run window (docs/SPEC.md D194, D229): every image of the folder and its outline where the image list says
(its centre and field; nothing is analysed), over which the user drags one rectangle. The images whose centre lies
inside it are chosen: highlighted, their count in words. A new drag replaces the rectangle. OK runs them as a test run
(the app); Cancel does nothing."""

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from affine_ransac.release import style
from affine_ransac.release.areas import Area, area_between
from affine_ransac.release.areas_dialog import DrawBox
from affine_ransac.release.image_layer import ImageLayer
from affine_ransac.release.views import mask_plot, rectangles_item, tile_image_item
from affine_ransac.view_points import box_outlines, tile_rectangles

HINT = "Drag a rectangle over the images: those whose centre lies inside it are analysed. The middle button pans."


class PartDialog(QtWidgets.QDialog):
    def __init__(self, records: list, rectangle: Area | None = None, parent=None):
        """records: the folder's images as the metadata reader gives them (image_path, center_x_nm, center_y_nm,
        fov_x_nm, fov_y_nm); rectangle: the one drawn last (mask nm), shown with its images chosen."""
        super().__init__(parent)
        self.setWindowTitle("Test run on part of the folder")
        self.resize(1400, 800)
        self.records = records
        self.centres = np.array([(r.center_x_nm, r.center_y_nm) for r in records], dtype=float).reshape(-1, 2)
        fields = np.array([(r.fov_x_nm, r.fov_y_nm) for r in records], dtype=float).reshape(-1, 2)
        self.origin = np.round(self.centres.mean(axis=0), -3)  # whole µm, as the tabs
        self.boxes = tile_rectangles((self.centres - self.origin) / 1000, fields / 1000)
        self.rectangle, self.inside = None, np.zeros(len(records), bool)

        self.box = DrawBox(self.drawn)
        self.box.drawing = True  # a left drag always draws; the middle button pans
        self.plot = mask_plot(self.origin, "", 1000, self.box)
        x, y = box_outlines(self.boxes)
        self.plot.plot(x, y, pen=pg.mkPen(style.TILES, width=1), connect="finite")
        places, sizes = (self.centres - self.origin) / 1000, fields / 1000
        self.sem = ImageLayer(self.plot, [str(r.image_path) for r in records], lambda k, image, full_shape:
                              tile_image_item(image, places[k], sizes[k][0], full_shape, sizes[k][1]))
        self.finished.connect(self.sem.release)
        self.chosen_item = None  # the chosen images, filled
        self.frame = QtWidgets.QGraphicsRectItem()  # the rectangle drawn
        self.frame.setPen(pg.mkPen(style.AREA, width=2))
        self.frame.setZValue(10)  # over the chosen images
        self.frame.hide()
        self.plot.addItem(self.frame, ignoreBounds=True)
        graphics = pg.GraphicsLayoutWidget()
        graphics.setBackground("w")
        graphics.addItem(self.plot)

        self.count = QtWidgets.QLabel()
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok |
                                             QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.ok = buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(self.count, stretch=1)
        bottom.addWidget(buttons)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel(HINT), stretch=1)
        top.addWidget(self.sem)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(graphics, stretch=1)
        layout.addLayout(bottom)

        if rectangle is not None:
            self.choose(rectangle)
        self.show_count()
        self.plot.autoRange()

    def drawn(self, corner_a, corner_b):
        """A rectangle dragged (data units: µm from the origin) chooses the images in it. A click (no size): none."""
        a, b = np.array(corner_a), np.array(corner_b)
        if np.any(np.abs(a - b) * 1000 < 1.0):
            return
        self.choose(area_between("Test run", self.origin + a * 1000, self.origin + b * 1000))

    def choose(self, rectangle: Area):
        """The images whose centre lies in the rectangle (edges included), drawn filled; the rectangle drawn."""
        self.rectangle = rectangle
        self.inside = rectangle.contains(self.centres)
        low = (np.array([rectangle.x_nm[0], rectangle.y_nm[0]]) - self.origin) / 1000
        high = (np.array([rectangle.x_nm[1], rectangle.y_nm[1]]) - self.origin) / 1000
        self.frame.setRect(QtCore.QRectF(low[0], low[1], high[0] - low[0], high[1] - low[1]))
        self.frame.show()
        if self.chosen_item is not None:
            self.plot.removeItem(self.chosen_item)
            self.chosen_item = None
        boxes = [box for box, inside in zip(self.boxes, self.inside) if inside]
        if boxes:
            self.chosen_item = rectangles_item(boxes, pg.mkPen(style.AREA_SELECTED, width=2),
                                               pg.mkBrush(style.AREA_SELECTED + "40"))
            self.plot.addItem(self.chosen_item)
        self.show_count()

    def show_count(self):
        """'84 of 2000 images'; OK only with an image chosen."""
        self.count.setText(f"{int(self.inside.sum())} of {len(self.records)} images")
        self.ok.setEnabled(bool(self.inside.any()))

    def chosen(self) -> list[str]:
        """The image files chosen, in the order of the image list."""
        return [str(r.image_path) for r, inside in zip(self.records, self.inside) if inside]
