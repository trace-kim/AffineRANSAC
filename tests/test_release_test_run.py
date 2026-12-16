"""MaskReg's test run on part of a folder (D194): the window that chooses the images in a rectangle, the run of those
images only, never saved, and the restarts that repeat it. Synthetic folders: they show what the code does, nothing
about the real images."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtWidgets

from affine_ransac.release import app as release_app, style
from affine_ransac.release.areas import Area, area_between
from affine_ransac.release.cache import BACKUPS, CACHE_NAME, cache_paths, load_cache
from affine_ransac.release.part_dialog import PartDialog
from affine_ransac.release.store import STORE_NAME
from test_analysis import write_contour_folder
from test_pipeline import frame_steps
from test_release import make_window, row_steps, wait
from test_release_areas import drag
from test_release_store import counted_extraction, write_grid_folder, write_settings

# rows measured forward only (D192): the stitching in measurement order places one row and warns, as known
pytestmark = pytest.mark.filterwarnings("ignore:SEM, measurement order stitching incomplete:UserWarning")

STEP, FOV = 2600.0, 2880.0  # nm: images overlapping by 280 nm
CORNER = (0, 1, 3, 4)  # of write_grid_folder's 3 x 3 images: the corner with the first image (2 rows of 2)


def records_at(steps) -> list:
    """Image records at these positions (in image steps), as the metadata reader gives them, each off by a seeded
    stage error; no files: the Test run window reads only their centres and fields."""
    rng = np.random.default_rng(3)
    return [SimpleNamespace(tile_id=f"T{k}", image_path=f"CD{k:06d}.jpg", oas_path=None,
                            center_x_nm=x * STEP + rng.normal(0, 30), center_y_nm=y * STEP + rng.normal(0, 30),
                            fov_x_nm=FOV, fov_y_nm=FOV) for k, (x, y) in enumerate(steps)]


@pytest.mark.parametrize("layout", ["rows", "frame"])
def test_the_window_chooses_the_images_whose_centre_lies_in_the_rectangle(layout):
    """A rectangle that cuts through images chooses those whose centre lies in it, not those it only overlaps: on rows
    measured forward only (4 rows of 6) and on a cell frame with its centre cross. A click keeps the rectangle, a new
    drag replaces it, and the rectangle given (the one drawn last) is shown with its images chosen."""
    style.setup()
    pg.mkQApp()
    if layout == "rows":  # the first two rows' first three images
        records, low, high, expected = records_at(row_steps(4, 6)), (-0.5, -1.4), (2.6, 0.5), [0, 1, 2, 6, 7, 8]
    else:  # the frame's upper-left corner: three images of the top edge, two of the left edge
        edges, cross = frame_steps(last=6)
        records, low, high, expected = records_at(edges + cross), (-0.5, 3.6), (2.6, 6.5), [0, 1, 2, 22, 23]
    low, high = np.array(low) * STEP, np.array(high) * STEP
    rectangle = area_between("Test run", low, high)
    centres = np.array([(r.center_x_nm, r.center_y_nm) for r in records])
    inside = np.all((centres >= low) & (centres <= high), axis=1)
    assert np.flatnonzero(inside).tolist() == expected
    overlapped = np.all((centres + FOV / 2 >= low) & (centres - FOV / 2 <= high), axis=1)
    assert (overlapped & ~inside).sum() >= 2  # images the rectangle cuts through, their centres outside: not chosen
    names = [records[k].image_path for k in expected]

    dialog = PartDialog(records)
    dialog.show()
    pg.mkQApp().processEvents()
    assert dialog.count.text() == f"0 of {len(records)} images" and not dialog.ok.isEnabled()
    to_view = lambda corner_nm: tuple((np.array(corner_nm) - dialog.origin) / 1000)  # data units: µm from the origin
    drag(dialog.box, to_view(high), to_view(low))  # corners in any order
    assert dialog.chosen() == names and dialog.ok.isEnabled()
    assert dialog.count.text() == f"{len(expected)} of {len(records)} images"
    assert len(dialog.chosen_item.opts["x0"]) == len(expected)  # the chosen images highlighted, only those
    assert dialog.rectangle.x_nm == pytest.approx(rectangle.x_nm) and dialog.frame.isVisible()

    drag(dialog.box, to_view((0.0, 0.0)), to_view((0.0, 0.0)))  # a click: no rectangle, the one before kept
    assert dialog.chosen() == names
    drag(dialog.box, to_view((20 * STEP, 20 * STEP)), to_view((30 * STEP, 30 * STEP)))  # where no image is
    assert dialog.chosen() == [] and dialog.chosen_item is None and not dialog.ok.isEnabled()
    assert dialog.count.text() == f"0 of {len(records)} images"
    dialog.close()

    again = PartDialog(records, rectangle)  # opened again: the rectangle drawn last
    assert again.chosen() == names and again.count.text() == f"{len(expected)} of {len(records)} images"
    again.close()


def chooses(images, rectangle=None, ok=True):
    """The Test run window (part_dialog.PartDialog), closed with OK having chosen these images and drawn this rectangle
    (ok False: Cancel). shown: what each window was opened with (records, rectangle drawn before)."""
    class Window:
        shown = []

        def __init__(self, records, drawn_before, parent):
            Window.shown.append((records, drawn_before))
            self.rectangle = rectangle

        def exec(self):
            return ok

        def chosen(self):
            return list(images)

        def deleteLater(self):
            pass
    return Window


def log_of(window) -> str:
    return window.log_view.toPlainText()


def run_files(data, tmp_path) -> list:
    return [path for path in cache_paths(data, tmp_path / "user cache") if path.exists()]


def test_a_test_run_analyses_only_the_chosen_images_and_its_restarts_repeat_them(tmp_path, monkeypatch):
    """With no folder open, the action asks for the folder and reads its image list; OK analyses the images chosen
    (and extracts those only), marks the run in words and saves nothing. A restart after a parameter change, the
    calibration-only one and Restart from the images repeat it on the same images; opening a folder that is then
    cancelled leaves it as it was. Analyse the whole folder analyses every image, extracts only those the test run
    did not, and saves."""
    data = tmp_path / "data"
    records = write_grid_folder(data)
    listed, asked = [], []
    monkeypatch.setattr(release_app, "image_records", lambda folder: listed.append(folder) or records)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *args: asked.append(args) or str(data))
    chosen = [str(records[k].image_path) for k in CORNER]
    monkeypatch.setattr(release_app, "PartDialog", chooses(chosen))
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *args: QtWidgets.QMessageBox.StandardButton.Yes)
    window = make_window(tmp_path)
    write_settings(window)
    pool = ThreadPoolExecutor(2)  # the extractions in this process, to count them
    monkeypatch.setattr(window, "kept_helpers", lambda: pool)
    extracted = counted_extraction(monkeypatch)
    assert window.actions["test_run"].text() == "&Test run on part of the folder..."
    assert window.actions["test_run"].isEnabled() and not window.actions["whole_folder"].isEnabled()

    window.actions["test_run"].trigger()
    wait(window)
    assert len(asked) == 1 and listed[0] == str(data)  # the folder asked for, its image list read
    assert sorted(extracted) == ["CD000000.jpg", "CD000001.jpg", "CD000003.jpg", "CD000004.jpg"]
    result = window.result
    assert result.part_of == 9 and result.tile_ids == ["T0", "T1", "T3", "T4"] and result.image_paths == chosen
    assert window.windowTitle().endswith("data - Test run: 4 of 9 images")
    assert window.status.idle.text().startswith("data: Test run: 4 of 9 images, not saved  |  4 tiles")
    text = log_of(window)
    assert f"=== Test run on 4 images of {data}" in text and "Test run: 4 of 9 images\n" in text
    assert "Images: 0 read from the store, 4 extracted" in text
    not_saved = "Test run: 4 of 9 images, not saved (the folder's saved run, if any, stays as it was)"
    assert text.count(not_saved) == 1 and "Result saved" not in text
    assert run_files(data, tmp_path) == [] and window.recent_folders() == []
    assert sorted(p.name for p in (data / STORE_NAME).glob("*.npz")) == [f"{name}.npz" for name in sorted(extracted)]
    assert window.actions["whole_folder"].isEnabled()

    window.apply_parameters(replace(window.settings(), max_match_nm=60.0))  # Restart the analysis now? Yes
    wait(window)
    assert window.result.image_paths == chosen and window.result.part_of == 9 and len(extracted) == 4
    assert window.result.settings.max_match_nm == 60.0 and "Images: 4 read from the store, 0 extracted" in log_of(window)

    window.apply_parameters(replace(window.settings(), moving_window_um=0.8))  # the calibration alone
    wait(window)
    assert "Redone: the calibration (moving_window_um 1.0 → 0.8)" in log_of(window)
    assert window.result.part_of == 9 and window.result.settings.moving_window_um == 0.8
    assert window.windowTitle().endswith("data - Test run: 4 of 9 images")

    window.actions["restart_images"].trigger()
    wait(window)
    assert "Images: 0 read from the store, 4 extracted (Restart from the images" in log_of(window)
    assert len(extracted) == 8 and window.result.image_paths == chosen
    assert log_of(window).count(not_saved) == 4 and run_files(data, tmp_path) == []

    with monkeypatch.context() as patch:  # opening a folder, cancelled: the test run shown stays one
        patch.setattr(window.job, "start", lambda work: window.job.cancelled.emit())
        window.open_folder(str(data))
    assert window.selection == chosen and window.actions["whole_folder"].isEnabled()

    window.actions["whole_folder"].trigger()
    wait(window)
    assert sorted(extracted[8:]) == ["CD000002.jpg", "CD000005.jpg", "CD000006.jpg", "CD000007.jpg", "CD000008.jpg"]
    assert "Images: 4 read from the store, 5 extracted" in log_of(window)
    assert window.result.part_of == 0 and len(window.result.tile_ids) == 9
    assert run_files(data, tmp_path) == [data / CACHE_NAME] and len(load_cache(data, tmp_path / "user cache")[0].tile_ids) == 9
    assert "Test run" not in window.windowTitle() and window.recent_folders() == [str(data)]
    assert not window.actions["whole_folder"].isEnabled() and len(asked) == 1
    pool.shutdown()
    window.close()


def test_a_test_run_leaves_the_folders_saved_run_as_it_was(tmp_path, monkeypatch):
    """The folder's saved run file is byte for byte the same after a test run of the folder open, after areas were
    drawn on it and after its contact sizes were measured; nothing else is written beside it. The rectangle drawn last
    is shown again; opening the folder again shows the saved run."""
    data = tmp_path / "data"
    records = write_grid_folder(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    window = make_window(tmp_path)
    write_settings(window)
    window.size_action.setChecked(True)  # the Contact size tab: the runs keep their tiles
    window.open_folder(str(data))
    wait(window)
    saved = (data / CACHE_NAME).read_bytes()
    assert window.result.areas == [] and window.result.contact_sizes is None

    rectangle = Area("Test run", (-700.0, 100.0), (-100.0, 700.0))
    chosen = [str(records[k].image_path) for k in CORNER]
    monkeypatch.setattr(release_app, "PartDialog", chooses(chosen, rectangle))
    window.actions["test_run"].trigger()  # a folder open: that folder, none asked for
    wait(window)
    assert window.result.part_of == 9 and window.result.tile_ids == ["T0", "T1", "T3", "T4"]
    assert "Images: 4 read from the store, 0 extracted" in log_of(window)

    drawn = Area("Corner", (-700.0, 0.0), (0.0, 700.0))

    class AreasWindow:  # the Areas window, closed with OK
        def __init__(self, result, parent):
            pass

        def exec(self):
            return True

        def areas(self):
            return [drawn]

        def deleteLater(self):
            pass
    monkeypatch.setattr(release_app, "AreasDialog", AreasWindow)
    window.edit_areas()
    assert not window.busy and window.result.areas == [drawn]  # shown, nothing to save
    window.measure_sizes(5.0)
    wait(window)
    assert window.result.contact_sizes is not None and len(window.result.contact_sizes.sem) > 0
    assert (data / CACHE_NAME).read_bytes() == saved and not (data / BACKUPS).exists()
    assert run_files(data, tmp_path) == [data / CACHE_NAME]
    text = log_of(window)
    assert text.count("not saved (the folder's saved run") == 1 and "saved with the run" not in text
    assert text.count("Result saved") == 1  # the folder's own run, when it was opened

    again = chooses([], ok=False)
    monkeypatch.setattr(release_app, "PartDialog", again)
    window.actions["test_run"].trigger()
    wait(window)
    assert again.shown[0][1] == rectangle  # the rectangle drawn last; Cancel: the test run stays
    assert window.result.part_of == 9 and window.selection == chosen

    window.open_folder(str(data))  # the folder opened again: its saved run, the test run ended
    wait(window)
    assert window.result.part_of == 0 and len(window.result.tile_ids) == 9 and window.selection is None
    assert window.result.areas == [] and window.result.contact_sizes is None
    assert "Test run" not in window.windowTitle() and not window.actions["whole_folder"].isEnabled()
    assert (data / CACHE_NAME).read_bytes() == saved
    window.close()


def test_with_no_folder_open_cancel_analyses_nothing_and_a_contour_folder_is_refused(tmp_path, monkeypatch):
    data = tmp_path / "data"
    records = write_grid_folder(data)
    listed = []
    monkeypatch.setattr(release_app, "image_records", lambda folder: listed.append(folder) or records)
    folders = iter([str(data), str(tmp_path / "csv")])
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *args: next(folders))
    cancelled = chooses([str(records[0].image_path)], Area("Test run", (0.0, 1.0), (0.0, 1.0)), ok=False)
    monkeypatch.setattr(release_app, "PartDialog", cancelled)
    window = make_window(tmp_path)
    write_settings(window)

    window.actions["test_run"].trigger()
    wait(window)
    assert listed == [str(data)] and cancelled.shown[0][0] is records and cancelled.shown[0][1] is None
    assert window.result is None and window.folder is None and window.selection is None
    assert window.test_rectangle is None  # Cancel: not remembered
    assert not (data / STORE_NAME).exists() and run_files(data, tmp_path) == []
    assert "Analysing" not in log_of(window) and not window.status.idle.isHidden()
    assert not window.actions["restart"].isEnabled()

    (tmp_path / "csv").mkdir()
    write_contour_folder(tmp_path / "csv")
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *args: said.append(args[2]))
    window.actions["test_run"].trigger()
    assert said == ["A test run needs a folder of SEM images."] and listed == [str(data)] and not window.busy
    window.close()


def test_a_test_run_that_stops_after_the_stitching_is_marked_and_repeated(tmp_path, monkeypatch):
    """Pattern contours without a design clip stops after the stitching (D156, D209): the partial result of a test run
    is marked as one, and the restart repeats it on the same images."""
    data = tmp_path / "data"
    records = write_grid_folder(data)
    for record in records:  # with its clips it would be compared with the design and calibrated
        record.oas_path = None
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *args: str(data))
    chosen = [str(records[k].image_path) for k in CORNER]
    monkeypatch.setattr(release_app, "PartDialog", chooses(chosen))
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *args: None)  # stitched by their contours
    window = make_window(tmp_path)
    write_settings(window, pattern="contours")
    pool = ThreadPoolExecutor(2)
    monkeypatch.setattr(window, "kept_helpers", lambda: pool)

    window.actions["test_run"].trigger()
    wait(window)
    assert window.failure is not None and window.failure.stitched_only and window.result.part_of == 9
    assert window.windowTitle().endswith("data - Test run: 4 of 9 images - stitched only")
    assert window.status.idle.text().startswith("data: Test run: 4 of 9 images, 4 images stitched by their contours")
    window.restart()
    wait(window)
    assert "Images: 4 read from the store, 0 extracted" in log_of(window)
    assert window.result.image_paths == chosen and window.result.part_of == 9
    assert run_files(data, tmp_path) == [] and window.recent_folders() == []
    pool.shutdown()
    window.close()
