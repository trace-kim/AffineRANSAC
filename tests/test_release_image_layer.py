"""The SEM images under the rectangles of the Areas window and the Test run window (docs/SPEC.md D229). Synthetic folder
of 3 x 3 images (an inner one with 8 neighbours): it shows what the code does, nothing about the real images."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

import gc
import threading
import time
import weakref
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtCore, QtWidgets

from affine_ransac.geometry.affine import apply_affine
from affine_ransac.io.sem_image import load_sem_image
from affine_ransac.release import analysis, app as release_app, image_layer, style
from affine_ransac.release.analysis import read_display_images, tile_affines
from affine_ransac.release.areas import Area
from affine_ransac.release.areas_dialog import AreasDialog
from affine_ransac.release.part_dialog import PartDialog
from affine_ransac.stitching import placement_corrections
from test_release import make_window, wait
from test_release_areas import contour_run
from test_release_store import grid_run, write_grid_folder, write_settings

# rows measured forward only (D192): the stitching in measurement order places one row and warns, as known
pytestmark = pytest.mark.filterwarnings("ignore:SEM, measurement order stitching incomplete:UserWarning")


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    """The records of the 3 x 3 images and their run."""
    folder = tmp_path_factory.mktemp("grid")
    records = write_grid_folder(folder)
    return records, grid_run(folder, records)


@pytest.fixture(autouse=True)
def app():
    style.setup()
    pg.mkQApp()


def until(condition, seconds=20):
    """The GUI thread's events handled until condition() holds."""
    end = time.time() + seconds
    while not condition() and time.time() < end:
        QtWidgets.QApplication.processEvents()
        time.sleep(0.005)
    assert condition()


def corners(item) -> np.ndarray:
    """An image item's (x_min, x_max, y_min, y_max) on the plot."""
    box = item.mapRectToParent(item.boundingRect())
    return np.array([box.left(), box.right(), box.top(), box.bottom()])


def outlines_of(dialog) -> np.ndarray:
    """Per tile its outline's (x_min, x_max, y_min, y_max) as drawn."""
    x, y = (values.reshape(-1, 6)[:, :5] for values in dialog.plot.listDataItems()[0].getOriginalDataset())
    return np.column_stack([x.min(axis=1), x.max(axis=1), y.min(axis=1), y.max(axis=1)])


def test_the_areas_window_shows_the_images_where_the_contacts_design_positions_lie(grid):
    """Read while the window is open, each under its outline, below everything else, at the tile's stitched and
    calibrated place: where the contacts, and so the areas, lie. SEM images unticked hides them. A tile not stitched has
    its outline at its nominal place and no image."""
    records, run = grid
    corrections = run.stitch.corrections.copy()
    corrections[8] = np.nan
    for r in (run, replace(run, stitch=replace(run.stitch, corrections=corrections))):
        r = replace(r, areas=[Area("Corner", (-700.0, 0.0), (0.0, 700.0))])
        dialog = AreasDialog(r)
        assert dialog.sem.box.isChecked() and "Reading the SEM images" in dialog.sem.note.text()
        until(lambda: dialog.sem.all_images() is not None and dialog.sem.note.text() == "")
        stitched = np.flatnonzero(np.isfinite(r.stitch.corrections).all(axis=1))
        assert len(dialog.sem.items) == len(stitched)
        shift = placement_corrections(r.stitch.corrections, r.design_stitch.corrections)["mean"][0]
        for item, k in zip(dialog.sem.items, stitched):
            height, width = item.image.shape
            at = item.mapToParent(QtCore.QPointF(width / 2, height / 2))
            expected = apply_affine(tile_affines(r)[k], (r.centers[k] + shift[k])[None])[0]
            np.testing.assert_allclose([at.x(), at.y()], (expected - dialog.origin) / 1000, atol=1e-9)
            np.testing.assert_allclose(corners(item), outlines_of(dialog)[k], atol=1e-6)
            assert item.zValue() < min(dialog.rois[0].zValue(), dialog.plot.listDataItems()[0].zValue())
        if len(stitched) < len(records):
            nominal = np.repeat((r.centers[8] - dialog.origin) / 1000, 2) + np.tile([-0.5, 0.5], 2) * r.sizes[8][0] / 1000
            np.testing.assert_allclose(outlines_of(dialog)[8], nominal, atol=1e-9)
        dialog.sem.box.setChecked(False)
        assert not any(item.isVisible() for item in dialog.sem.items)
        dialog.sem.box.setChecked(True)
        assert all(item.isVisible() for item in dialog.sem.items)
        dialog.close()


def test_the_test_run_window_shows_every_image_inside_its_outline(grid):
    """Where the image list places it, the image's top row at the top, below the highlight of the images chosen."""
    records, _ = grid
    dialog = PartDialog(records, Area("Test run", (-700.0, 100.0), (-100.0, 700.0)))
    until(lambda: dialog.sem.all_images() is not None and dialog.sem.note.text() == "")
    for k, item in enumerate(dialog.sem.items):
        np.testing.assert_allclose(corners(item), dialog.boxes[k], atol=1e-9)
        np.testing.assert_array_equal(item.image[::-1], load_sem_image(records[k].image_path))
        assert item.zValue() < dialog.chosen_item.zValue() < dialog.frame.zValue()
    assert len(dialog.sem.items) == 9
    dialog.close()


def test_an_image_that_cannot_be_read_is_named_and_the_window_works_without_it(grid, tmp_path):
    records, _ = grid
    missing = [replace_path(r, tmp_path / "gone <b>.jpg") if k == 4 else r for k, r in enumerate(records)]
    dialog = PartDialog(missing)
    until(lambda: "could not be read" in dialog.sem.note.text())
    assert dialog.sem.note.text() == "SEM image 5 of 9 could not be read: gone <b>.jpg"
    assert dialog.sem.note.textFormat() == QtCore.Qt.TextFormat.PlainText and "<b>" not in dialog.sem.note.toolTip()
    assert len(dialog.sem.items) == 4 and dialog.sem.all_images() is None  # those before it stay
    dialog.drawn((-1.0, -1.0), (1.0, 1.0))
    assert dialog.ok.isEnabled() and len(dialog.chosen()) == 9
    dialog.close()


def replace_path(record, path):
    return type(record)(**{**vars(record), "image_path": path})


def test_closing_the_window_stops_the_reading(grid, monkeypatch):
    """No image is read after the one in hand, none is drawn on the closed window, and the thread ends."""
    records, _ = grid
    go, drawn = threading.Event(), []

    def slowly(paths):
        for k in range(len(paths)):
            if k == 2:
                go.wait(20)
            drawn.append(k)
            yield np.zeros((8, 8), np.uint8), (8, 8)
    monkeypatch.setattr(image_layer, "display_images", slowly)
    before = set(threading.enumerate())
    dialog = PartDialog(records)
    dialog.show()
    until(lambda: len(dialog.sem.items) == 2)
    dialog.reject()
    go.set()
    until(lambda: not set(threading.enumerate()) - before)
    QtWidgets.QApplication.processEvents()
    assert drawn == [0, 1, 2] and len(dialog.sem.items) == 2 and dialog.sem.all_images() is None


def test_a_closed_window_lets_go_of_its_images(grid):
    """At once, without the garbage collector: the test run the window starts needs the memory. The Areas window's are
    there for the app to take, held by nothing else."""
    records, run = grid
    for make in (lambda: PartDialog(records), lambda: AreasDialog(run)):
        gc.collect()
        gc.disable()
        try:
            dialog = make()
            dialog.show()
            until(lambda: dialog.sem.all_images() is not None)
            image = weakref.ref(dialog.sem.images[0][0])
            dialog.reject()
            if isinstance(dialog, AreasDialog):
                assert image() is not None and len(dialog.sem.all_images()) == 9
                dialog.sem.images.clear()
            assert image() is None
        finally:
            gc.enable()


def test_a_contour_csv_run_has_no_images_to_show(tmp_path):
    dialog = AreasDialog(contour_run(tmp_path))
    dialog.show()
    assert dialog.sem.isHidden() and dialog.sem.all_images() is None and dialog.sem.items == []
    dialog.close()


def test_the_app_keeps_the_images_the_areas_window_read(tmp_path, monkeypatch):
    """Closed (here with Cancel) before the last image: nothing kept. Closed after it: every tab has the images, no
    box ticked, and the window opened again shows them at once, reading nothing."""
    data = tmp_path / "data"
    records = write_grid_folder(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    window = make_window(tmp_path)
    write_settings(window)
    window.open_folder(str(data))
    wait(window)

    opened, read = [], []
    monkeypatch.setattr(image_layer, "display_images",
                        lambda paths: read.append(len(paths)) or analysis.display_images(paths))

    def closed_when(condition):
        def execute(dialog):
            until(lambda: condition(dialog))
            opened.append(len(dialog.sem.items))
            dialog.reject()
            return False
        monkeypatch.setattr(AreasDialog, "exec", execute)
        window.edit_areas()
    closed_when(lambda dialog: True)
    assert window.images is None and window.stitching_view.load_button.isEnabled()
    closed_when(lambda dialog: dialog.sem.all_images() is not None)
    assert len(window.images) == 9 and window.registration_view.backdrop.images is window.images
    assert window.stitching_view.images_box.isEnabled() and not window.stitching_view.images_box.isChecked()
    assert not window.registration_view.backdrop.box.isChecked()
    closed_when(lambda dialog: True)
    assert opened[1:] == [9, 9] and read == [9, 9]
    window.close()


def test_the_images_for_display_come_in_order_reduced_to_the_budget(grid, monkeypatch):
    """Read several at a time, they are what one after the other gives; Cancel (progress raising) ends the reading."""
    paths = [str(r.image_path) for r in grid[0]]
    full = [load_sem_image(path) for path in paths]
    for (image, shape), expected in zip(read_display_images(paths), full, strict=True):
        assert shape == expected.shape
        np.testing.assert_array_equal(image, expected)
    monkeypatch.setattr(analysis, "IMAGE_BUDGET_PX", full[0].size * len(paths) / 4)
    assert {image.shape for image, _ in read_display_images(paths)} == {tuple(n // 2 for n in full[0].shape)}

    def cancelled(fraction, stage):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        read_display_images(paths, cancelled)
