"""The Pins window of the Stitching tab (docs/SPEC.md D196): the run's pins, each image aligned by hand with its offset
and, in words, which images of the run it covers; Remove (selected) and Remove all. OK hands back the pins left (the
app restarts the analysis from the stitching if any was removed); Cancel changes nothing."""

from pathlib import Path

from pyqtgraph.Qt import QtWidgets

from affine_ransac.release.analysis import ReleaseResult, pin_sources_in, pins_not_for
from affine_ransac.release.pins import Pin, cover_text, offset_text

HINT = "Removing a pin restarts the analysis from the stitching on OK."


def covers(r: ReleaseResult, n: int) -> str:
    """What pin n of the run covers there, in words (pins.cover_text)."""
    pin = r.pins[n]
    if pins_not_for(r.kind, r.settings):
        return "kept, not applied in this run"
    files = [Path(p).name for p in r.image_paths]
    if pin.image not in files:
        return cover_text(pin, 0, None)
    return cover_text(pin, int((pin_sources_in(r) == n).sum()), int(r.stripe[files.index(pin.image)]))


class PinsDialog(QtWidgets.QDialog):
    def __init__(self, result: ReleaseResult, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pins: images aligned by hand")
        self.resize(800, 400)
        self.kept = list(result.pins)
        self.table = QtWidgets.QTableWidget(len(self.kept), 3)
        self.table.setHorizontalHeaderLabels(["Image", "Offset from its stage position", "Covers"])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        for row, pin in enumerate(self.kept):
            for column, text in enumerate((pin.image, offset_text(pin.offset_nm), covers(result, row))):
                self.table.setItem(row, column, QtWidgets.QTableWidgetItem(text))
        remove, remove_all = QtWidgets.QPushButton("Remove"), QtWidgets.QPushButton("Remove all")
        remove.setToolTip("Remove the pins selected in the list")
        remove.clicked.connect(self.remove_selected)
        remove_all.clicked.connect(self.remove_all)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok |
                                             QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(remove)
        row.addWidget(remove_all)
        row.addStretch(1)
        row.addWidget(buttons)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.table, stretch=1)
        layout.addWidget(QtWidgets.QLabel(HINT))
        layout.addLayout(row)

    def remove_selected(self):
        for row in sorted((index.row() for index in self.table.selectionModel().selectedRows()), reverse=True):
            self.table.removeRow(row)
            del self.kept[row]

    def remove_all(self):
        self.table.setRowCount(0)
        self.kept = []

    def pins(self) -> list[Pin]:
        """The pins left, in their order."""
        return list(self.kept)
