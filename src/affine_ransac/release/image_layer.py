"""The SEM images under the rectangles drawn in the Areas window and the Test run window (docs/SPEC.md D229), so that the
user sees the pattern a rectangle takes in. They are read in a thread of their own while the window is used, each shown
as soon as it is read; closing the window stops the reading."""

import html
import threading
from contextlib import closing
from pathlib import Path

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from affine_ransac.release.analysis import display_images


class ImageReader(QtCore.QObject):
    """Reads the images (analysis.display_images) in a background thread: `read` for each, in order, then `ended`; both
    arrive in the GUI thread. A window's own reader, not the app's job: the window is used meanwhile."""
    read = QtCore.Signal(object)  # (image, shape of the full image)
    ended = QtCore.Signal(str)    # "": every image read; else why it stopped

    def __init__(self):
        super().__init__()
        self.stopped = threading.Event()

    def start(self, paths: list[str]):
        threading.Thread(target=self._run, args=(paths,), daemon=True).start()

    def _run(self, paths):
        try:
            with closing(display_images(paths)) as images:
                for image in images:
                    if self.stopped.is_set():
                        return
                    self.read.emit(image)
        except Exception as error:
            self.ended.emit(f"{type(error).__name__}: {error}")
        else:
            self.ended.emit("")


class ImageLayer(QtWidgets.QWidget):
    """The images on a window's plot, under everything else there, and their controls in one row: SEM images (ticked at
    start) and, while they are read, how many are there."""

    def __init__(self, plot: pg.PlotItem, paths: list[str], item_of, images: list | None = None):
        """item_of(k, image, full_shape): image k as an item of the plot (views.tile_image_item), None if it has no place.
        images: those read before (the app's, analysis.read_display_images), shown at once; None: read here. Without
        paths (contour CSVs) there is nothing to show and the row is hidden."""
        super().__init__()
        self.plot, self.paths, self.item_of = plot, paths, item_of
        self.images, self.items = [], []
        self.box = QtWidgets.QCheckBox("SEM images")
        self.box.setToolTip("The SEM images under the rectangles")
        self.box.setChecked(True)
        self.box.toggled.connect(lambda on: [item.setVisible(on) for item in self.items])
        self.note = QtWidgets.QLabel()
        self.note.setTextFormat(QtCore.Qt.TextFormat.PlainText)  # an error names a file
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.note)
        row.addWidget(self.box)
        if not paths:
            self.hide()
        self.reader = ImageReader()
        self.reader.read.connect(self.add)
        self.reader.ended.connect(self.ended)
        if images is not None:
            for image in images:
                self.add(image)
            self.ended("")
        elif paths:
            self.note.setText("Reading the SEM images...")
            self.reader.start(paths)

    def add(self, image: tuple):
        """The next image read, on the plot."""
        if self.reader.stopped.is_set():  # the window is closed
            return
        item = self.item_of(len(self.images), *image)
        self.images.append(image)
        self.note.setText(f"Reading the SEM images: {len(self.images)} of {len(self.paths)}")
        if item is not None:
            item.setAutoDownsample(True)  # zoomed out, a fine pattern averaged, not sampled to a false one
            item.setVisible(self.box.isChecked())
            self.plot.addItem(item, ignoreBounds=True)
            item.setZValue(-200)  # after addItem, which lifts it
            self.items.append(item)

    def ended(self, problem: str):
        """Nothing more comes: the row says nothing, or which image could not be read (why: its tooltip)."""
        k = len(self.images)  # they come in order: the one after the last read
        self.note.setText(f"SEM image {k + 1} of {len(self.paths)} could not be read: {Path(self.paths[k]).name}"
                          if problem and k < len(self.paths) else "")
        self.note.setToolTip(html.escape(problem))

    def all_images(self) -> list | None:
        """Every image, once all are read (for the app's tabs); else None."""
        return self.images if self.paths and len(self.images) == len(self.paths) else None

    def stop(self):
        """The window is closed: nothing more is read and the plot lets go of its images; all_images stay to be taken."""
        self.reader.stopped.set()
        for item in self.items:
            item.clear()

    def release(self):
        """stop, for a window whose images nobody takes: they are let go now, not when Python next collects the closed
        window (up to IMAGE_BUDGET_PX, while the analysis it started needs the memory)."""
        self.stop()
        self.images.clear()
