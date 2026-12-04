"""MaskReg's alignment by hand (D196): the pins, the stitching that starts from them, the Align by hand and Pins windows
and the restarts that keep them. Synthetic and seeded folders: they show what the code does, nothing about the real
images."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtWidgets

from affine_ransac.analysis import STITCH_METHODS, Settings
from affine_ransac.pipeline import measured_pairs
from affine_ransac.release import analysis as release_analysis
from affine_ransac.release import app as release_app
from affine_ransac.release import style
from affine_ransac.release.align_dialog import AlignDialog
from affine_ransac.release.analysis import (HORIZONTAL_LS, AnalysisFailed, analyse_folder, pinned_offsets,
                                           pins_not_for, stitch_pinned, stitching_points)
from affine_ransac.release.cache import load_cache, save_cache
from affine_ransac.release.pins import Pin, offset_text, pin_sources, pins_from_list, pins_to_list, with_pin
from affine_ransac.release.pins_dialog import PinsDialog
from affine_ransac.release.store import store_for
from affine_ransac.release.views import StitchingView, tile_details
from test_pipeline import FOV, GRID_50, LATTICE, mosaic, visible, write_design, write_tile
from test_release import make_window, wait
from test_analysis import write_contour_folder
from test_release_areas import drag
from test_release_store import GRID, assert_same_run, counted_extraction, write_settings
from test_release_test_run import chooses

# rows measured forward only (D192): the stitching in measurement order places one row and warns, as known
pytestmark = pytest.mark.filterwarnings("ignore:SEM, measurement order stitching incomplete:UserWarning")

STEP = 500.0  # nm between neighbouring images (fields of FOV = 720 nm: overlaps of 220 nm)
PITCH = 90.0  # of test_pipeline's LATTICE
OFF = np.array([60.0, 0.0])  # the inner image's stage error beyond the others': more than half a pitch
SETTINGS = replace(GRID, max_match_nm=100.0)  # the release's search, a pitch and more


def write_offset_grid(folder) -> tuple[list, np.ndarray]:
    """3 x 3 synthetic SEM images with their .oas files, named CD000000.jpg ... in measurement order (rows along x,
    each next row lower, the user's raster, D192), each off by a seeded stage error; the inner one, CD000004 (8
    neighbours), off by OFF more. Returns the records, as the metadata reader gives them, and where each image really
    lies from its stage position (nm)."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    records, truth = [], []
    for k in range(9):
        row, column = divmod(k, 3)
        nominal = np.array([(column - 1) * STEP, (1 - row) * STEP])
        truth.append(rng.normal(0, 2.0, 2) + (OFF if k == 4 else 0.0))
        write_tile(folder / f"CD{k:06d}.jpg", nominal + truth[-1], seed=k)
        write_design(folder / f"CD{k:06d}.oas", visible(LATTICE - nominal, margin=0))
        records.append(SimpleNamespace(tile_id=f"T{k}", image_path=folder / f"CD{k:06d}.jpg",
                                       oas_path=folder / f"CD{k:06d}.oas", center_x_nm=float(nominal[0]),
                                       center_y_nm=float(nominal[1]), fov_x_nm=FOV, fov_y_nm=FOV))
    return records, np.array(truth)


def misplaced(corrections, truth, others=slice(None)) -> np.ndarray:
    """How far each image is placed from where it really is, relative to the others (their mean taken off)."""
    off = corrections - truth
    return off - off[others].mean(axis=0)


def true_offset(truth) -> np.ndarray:
    """Where the inner image really is from its stage position, among its 8 neighbours."""
    return truth[4] - np.delete(truth, 4, axis=0).mean(axis=0)


def log_of(window) -> str:
    return window.log_view.toPlainText()


def test_a_pin_covers_its_image_or_also_the_images_measured_after_it_in_its_stripe():
    names = [f"CD{k:06d}.jpg" for k in range(9)]
    stripe, order = np.repeat([0, 1, 2], 3), np.arange(9)
    rest = Pin("CD000003.jpg", (90.0, 0.0), rest_of_stripe=True)
    middle = Pin("CD000004.jpg", (-90.0, 0.0), rest_of_stripe=True)
    own = Pin("CD000005.jpg", (0.0, 5.0))
    none = [-1, -1, -1]
    assert pin_sources([rest], names, stripe, order).tolist() == none + [0, 0, 0] + none  # its stripe only
    assert pin_sources([middle], names, stripe, order).tolist() == none + [-1, 0, 0] + none  # not the one before it
    assert pin_sources([rest, own], names, stripe, order).tolist() == none + [0, 0, 1] + none  # its own pin wins
    assert pin_sources([middle, rest], names, stripe, order).tolist() == none + [1, 0, 0] + none  # the later one on
    # the measurement order, not the list's: the middle stripe measured from the right
    assert pin_sources([middle], names, stripe, np.array([0, 1, 2, 5, 4, 3, 6, 7, 8])).tolist() == \
        none + [0, 0, -1] + none

    lines = []
    offsets = pinned_offsets([rest, Pin("CD000099.jpg", (1.0, 1.0))], names, stripe, order, lines.append)
    assert offsets[3:6].tolist() == [[90.0, 0.0]] * 3 and not np.delete(offsets, [3, 4, 5], axis=0).any()
    assert lines == ["Aligned by hand: CD000003.jpg, its stitching started (+90.0, +0.0) nm from its stage position; "
                     "covers this image and the 2 images measured after it in stripe 2",
                     "1 pin(s) kept, not applied (their images are not in this run): ['CD000099.jpg']"]

    assert pins_from_list(pins_to_list([rest, own])) == [rest, own]
    with pytest.raises(ValueError, match="not a list of pins"):
        pins_from_list([{"image": "CD000003.jpg"}])
    moved = Pin("CD000003.jpg", (1.0, 2.0))
    assert with_pin([rest, own], moved) == [moved, own] and with_pin([rest, own], middle) == [rest, own, middle]


def test_without_an_offset_the_stitching_is_that_of_before(monkeypatch):
    """No offset: stitch_pinned hands stitch_sem the very points it was given and returns what it returns, so a run
    without pins is bit for bit a run before D196 (the numbers recorded in test_release_versions, unchanged)."""
    given, returned = [], (object(), [])
    monkeypatch.setattr(release_analysis, "stitch_sem", lambda *args: given.append(args) or returned)
    points, centers, sizes = [np.ones((3, 2)), np.ones((3, 2))], np.zeros((2, 2)), np.ones((2, 2))
    assert stitch_pinned(points, centers, sizes, set(), GRID, print, ["T0", "T1"], np.zeros((2, 2))) is returned
    assert given[0][0] is points and given[0][1] is centers


@pytest.mark.parametrize("method", STITCH_METHODS)
def test_a_pin_near_the_true_offset_makes_every_method_place_the_image_right(method):
    """An image more than half a pitch off its stage position: every method places it a whole pitch off (the one
    nearest the stage position pairs as well); started from a pin near where it is, every method places it right,
    the corrections told from the stage positions (averaging zero, each used overlap's shift theirs)."""
    errors = np.random.default_rng(2).normal(0, 2, (12, 2))
    errors[5] = (35.0, 0.0)  # GRID_50: a pitch of 50 nm
    points, centers, fovs, truth = mosaic(errors, GRID_50, step=800.0)
    pairs, s, ids = measured_pairs(centers, fovs, np.arange(12)), Settings(max_match_nm=100.0, stitch_method=method), \
        [f"T{k}" for k in range(12)]
    others = np.arange(12) != 5

    stitch, _ = stitch_pinned(points, centers, fovs, pairs, s, lambda line: None, ids, np.zeros((12, 2)))
    off = misplaced(stitch.corrections, truth, others)
    assert off[5] == pytest.approx((-50.0, 0.0), abs=0.5) and np.abs(off[others]).max() < 0.5

    offsets = np.zeros((12, 2))
    offsets[5] = (33.0, 0.0)
    stitch, _ = stitch_pinned(points, centers, fovs, pairs, s, lambda line: None, ids, offsets)
    assert np.abs(misplaced(stitch.corrections, truth, others)).max() < 0.5
    assert np.isfinite(stitch.corrections).all() and np.abs(stitch.corrections.mean(axis=0)).max() < 1e-9
    assert stitch.corrections[5] - stitch.corrections[others].mean(axis=0) == pytest.approx(
        truth[5] - truth[others].mean(axis=0), abs=0.5)  # from its stage position: (35, 0) and the noise
    assert any(5 in (p.i, p.j) for p in stitch.pairs)
    for p in stitch.pairs:  # t_i − t_j = d_ij, as at the stage positions
        assert stitch.corrections[p.i] - stitch.corrections[p.j] == pytest.approx(p.fit.shift, abs=1.0)


def test_pins_act_on_the_image_runs_of_contacts_only_and_are_kept_by_every_run(tmp_path):
    lines = []
    pin = Pin("1.csv", (5.0, 0.0))
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        run = analyse_folder(tmp_path, "contour CSV", Settings(), log=lines.append, pins=[pin])
    assert run.pins == [pin] and f"1 pin(s) kept, not applied: {pins_not_for('contour CSV', Settings())}" in lines
    assert stitching_points(run)[0] is run.sem_points[0]
    assert "pair" in pins_not_for("contour CSV", Settings())  # each a sentence saying why
    assert "own" in pins_not_for("images", Settings(pattern=HORIZONTAL_LS))
    assert "own" in pins_not_for("images", Settings(pattern="contours")) and not pins_not_for("images", Settings())
    path = save_cache(run, tmp_path / "user")
    assert load_cache(tmp_path, tmp_path / "user")[0].pins == [pin] and path.exists()

    style.setup()
    pg.mkQApp()
    view = StitchingView(run, use_opengl=False, on_align=lambda tile: None, on_pins=lambda: None)
    view.select(("tile", 0))
    assert not view.align_button.isEnabled() and view.align_button.toolTip() == pins_not_for("contour CSV", Settings())
    assert view.pins_button.isEnabled() and "1 pin kept, not applied in this run." in view.status.text()
    view.close()


def test_a_pin_on_the_rest_of_a_stripe_moves_only_the_later_images_of_that_stripe(tmp_path, monkeypatch):
    records, truth = write_offset_grid(tmp_path)
    lines, store, given, original = [], store_for(tmp_path, None, print), [], release_analysis.stitch_sem
    monkeypatch.setattr(release_analysis, "stitch_sem", lambda points, *args: given.append(points) or
                        original(points, *args))
    pin = Pin("CD000003.jpg", (5.0, 0.0), rest_of_stripe=True)
    run = analyse_folder(tmp_path, "images", SETTINGS, records, lines.append, store=store, pins=[pin])
    for points in (given[0], stitching_points(run)):  # what the stitching was given, and what the tab says it was
        moved = [k for k, (a, b) in enumerate(zip(points, run.sem_points)) if not np.array_equal(a, b)]
        assert moved == [3, 4, 5] and np.allclose(points[5] - run.sem_points[5], (5.0, 0.0))
    assert ("Aligned by hand: CD000003.jpg, its stitching started (+5.0, +0.0) nm from its stage position; covers "
            "this image and the 2 images measured after it in stripe 2") in lines
    assert "aligned by hand: (+5.0, +0.0) nm, by the pin of CD000003.jpg (the rest of its stripe)" in \
        tile_details(run, 5)
    assert "aligned by hand" not in tile_details(run, 2) and "aligned by hand" not in tile_details(run, 6)


def placed(window, k) -> np.ndarray:
    """The Stitching tab's measured centres of image k as drawn at the placement shown, plot data."""
    view, r = window.stitching_view, window.result
    start = sum(len(p) for p in r.sem_points[:k])
    x, y = view.layers["Measured centres"].getData()
    return np.column_stack((x, y))[start:start + len(r.sem_points[k])]


def far_from(points, others) -> np.ndarray:
    """Per point, how far the nearest of the others lies."""
    return np.linalg.norm(points[:, None] - others[None], axis=2).min(axis=1)


def test_align_by_hand_keeps_a_pin_that_every_restart_keeps_and_removing_it_restores_the_run(tmp_path, monkeypatch):
    """On a 3 x 3 grid whose inner image is more than half a pitch off: the stitching places it a pitch off. Align by
    hand... (one image selected) lists where it really is; a click there updates the counts; OK keeps the pin and
    restarts from the stitching (nothing extracted), which places it right and says so. The pin stays through the run
    file, a stitching restart, the calibration-only one, Restart from the images and opening the folder again; the
    Pins window lists it and Remove all restores the run without it."""
    data = tmp_path / "data"
    records, truth = write_offset_grid(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *args: QtWidgets.QMessageBox.StandardButton.Yes)
    window = make_window(tmp_path)
    write_settings(window)
    pool = ThreadPoolExecutor(2)  # the extractions in this process, to count them
    monkeypatch.setattr(window, "kept_helpers", lambda: pool)
    window.open_folder(str(data))
    wait(window)
    first = window.result
    off = misplaced(first.stitch.corrections, truth, np.arange(9) != 4)
    assert off[4] == pytest.approx((-PITCH, 0.0), abs=1.0) and first.pins == []  # a whole pitch off

    view = window.stitching_view
    assert view.align_button.text() == "Align by hand..." and view.pins_button.text() == "Pins..."
    assert not view.align_button.isEnabled() and not view.pins_button.isEnabled()  # nothing selected, no pins
    view.select(("tile", 4))
    assert view.align_button.isEnabled() and not view.pins_button.isEnabled()
    view.update_state(busy=True)
    assert not view.align_button.isEnabled()
    view.update_state(busy=False)
    assert view.align_button.isEnabled()

    style.setup()
    dialog = AlignDialog(first, 4, None)
    dialog.show()
    pg.mkQApp().processEvents()
    assert len(dialog.placed) == 8 and dialog.offset == pytest.approx(first.stitch.corrections[4] - dialog.base)
    texts = [dialog.list.item(n).text() for n in range(dialog.list.count())]
    rows = [n for n, p in enumerate(dialog.positions) if np.linalg.norm(p - true_offset(truth)) < 1.0]
    assert len(rows) == 1 and texts[0].startswith("(+0.0, +0.0) nm") and texts[0].endswith(", the stage position")
    assert sum(text.endswith(", where the stitching put it") for text in texts) == 1
    assert dialog.positions[0].tolist() == [0.0, 0.0]
    at_stitched = dialog.counts.text().splitlines()
    assert len(at_stitched) == 8 and at_stitched[3].startswith("T3 (left): pairs up: ")
    dialog.list.itemClicked.emit(dialog.list.item(rows[0]))
    assert dialog.offset.tolist() == dialog.positions[rows[0]].tolist() and dialog.list.currentRow() == rows[0]
    at_true = dialog.counts.text().splitlines()
    assert at_true != at_stitched and all(line.split(": pairs up: ")[1].split(" of ")[0] ==
                                          line.split(" of ")[1] for line in at_true)  # each neighbour: all it sees
    assert dialog.offset_label.text() == f"Offset from its stage position: {offset_text(dialog.offset)}"
    chosen = dialog.offset.copy()
    dialog.nudge(1, 0)  # an arrow key
    assert dialog.offset == pytest.approx(chosen + (1.0, 0.0)) and dialog.list.currentRow() == -1
    dialog.shortcuts[2].activated.emit()  # the up arrow: y up, as the plot
    assert dialog.offset == pytest.approx(chosen + (1.0, 1.0))
    drag(dialog.box, (0.0, 0.0), (-1.0, -1.0), finish=False)  # a drag moves it with the mouse
    drag(dialog.box, (0.0, 0.0), (-1.0, -1.0))
    assert dialog.offset == pytest.approx(chosen) and dialog.pin() == Pin("CD000004.jpg", tuple(dialog.offset))
    dialog.rest_of_stripe.setChecked(True)
    assert dialog.pin().rest_of_stripe and "(1 image measured after it)" in dialog.rest_of_stripe.text()
    dialog.close()
    images = [(np.full((64, 64), 100 + k, np.uint8), (512, 512)) for k in range(9)]  # as the app's loader gives
    shown = AlignDialog(first, 4, images)  # its own SEM image over its neighbours', moved with it
    shown.move_to(chosen)
    assert shown.image_item.opacity() == 0.5 and (shown.image_item.pos().x(), shown.image_item.pos().y()) == \
        pytest.approx(tuple(chosen))
    shown.close()

    class Chosen(AlignDialog):  # OK on the position where it really is
        def exec(self):
            self.list.itemClicked.emit(self.list.item(rows[0]))
            return True
    monkeypatch.setattr(release_app, "AlignDialog", Chosen)
    extracted = counted_extraction(monkeypatch)
    view.align_button.click()
    wait(window)
    pin = Pin("CD000004.jpg", tuple(chosen))
    pinned = window.result
    assert extracted == [] and "Images: 9 read from the store, 0 extracted" in log_of(window)
    assert f"=== Restarting the analysis of {data} from the stitching, the pins changed (1 now)" in log_of(window)
    assert pinned.pins == [pin] and np.abs(misplaced(pinned.stitch.corrections, truth)).max() < 1.0
    assert (f"Aligned by hand: CD000004.jpg, its stitching started {offset_text(pin.offset_nm)} from its stage "
            f"position; covers this image") in pinned.log
    assert pinned.stitch.corrections[4] - np.delete(pinned.stitch.corrections, 4, axis=0).mean(axis=0) == \
        pytest.approx(true_offset(truth), abs=1.0)  # told from its stage position
    assert load_cache(data, tmp_path / "user cache")[0].pins == [pin]

    # the Stitching tab says it in words and draws it where it is: at its stage position only in Nominal
    view = window.stitching_view
    assert "Method: all overlaps. 1 image aligned by hand." in view.status.text()
    assert f"aligned by hand: {offset_text(pin.offset_nm)}" in tile_details(pinned, 4)
    assert view.pins_button.isEnabled()
    stage = pinned.sem_points[4] - view.origin
    final = stage + pinned.stitch.corrections[4]
    for index, expected in ((0, final), (1, stage)):  # Stitched, Nominal
        view.placement.setCurrentIndex(index)
        assert placed(window, 4) == pytest.approx(expected)
    view.placement.setCurrentIndex(2)  # Stitched + affine: from the final position, each contact on its design
    design = np.column_stack(view.layers["Design centres"].getData())
    assert far_from(placed(window, 4), design).max() < 1.0
    view.placement.setCurrentIndex(1)
    assert far_from(placed(window, 4), design).min() > PITCH / 4  # at its stage position, 60 nm off

    # every restart of the folder keeps it
    window.apply_parameters(replace(window.settings(), max_match_nm=90.0))  # from the stitching
    wait(window)
    assert window.result.pins == [pin] and np.abs(misplaced(window.result.stitch.corrections, truth)).max() < 1.0
    window.apply_parameters(replace(window.settings(), moving_window_um=0.8))  # the calibration alone
    wait(window)
    assert "Redone: the calibration (moving_window_um 1.0 → 0.8)" in log_of(window) and window.result.pins == [pin]
    window.actions["restart_images"].trigger()
    wait(window)
    assert len(extracted) == 9 and window.result.pins == [pin]
    window.open_folder(str(data))  # the saved run
    wait(window)
    assert "Saved analysis of" in log_of(window) and window.result.pins == [pin]

    # the Pins window lists it; Remove all restarts from the stitching, the run as it was without it
    window.apply_parameters(replace(window.settings(), max_match_nm=first.settings.max_match_nm,
                                    moving_window_um=first.settings.moving_window_um))  # those of the first run
    wait(window)
    assert window.result.settings == first.settings and window.result.pins == [pin]
    listed = PinsDialog(window.result)
    assert [listed.table.item(0, column).text() for column in range(3)] == \
        ["CD000004.jpg", offset_text(pin.offset_nm), "this image"]
    listed.close()

    class RemovedAll(PinsDialog):
        def exec(self):
            self.remove_all()
            return True
    monkeypatch.setattr(release_app, "PinsDialog", RemovedAll)
    window.stitching_view.pins_button.click()
    wait(window)
    assert window.result.pins == [] and len(extracted) == 9
    assert "from the stitching, the pins changed (0 now)" in log_of(window)
    assert_same_run(window.result, first)
    assert not window.stitching_view.pins_button.isEnabled()
    pool.shutdown()
    window.close()


def test_a_test_runs_pins_apply_to_the_whole_folder_and_one_not_in_the_run_is_kept(tmp_path, monkeypatch):
    data = tmp_path / "data"
    records, truth = write_offset_grid(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    corner = [str(records[k].image_path) for k in (0, 1, 3, 4)]
    monkeypatch.setattr(release_app, "PartDialog", chooses(corner))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *args: str(data))
    window = make_window(tmp_path)
    write_settings(window)
    pool = ThreadPoolExecutor(2)
    monkeypatch.setattr(window, "kept_helpers", lambda: pool)
    window.actions["test_run"].trigger()
    wait(window)
    assert window.result.part_of == 9

    pins = [Pin("CD000004.jpg", tuple(true_offset(truth))), Pin("CD000008.jpg", (0.0, 0.0))]
    extracted = counted_extraction(monkeypatch)
    window.restart(pins=pins)  # as OK in the Align window does
    wait(window)
    test_run = window.result
    assert test_run.part_of == 9 and test_run.image_paths == corner and test_run.pins == pins and extracted == []
    assert ("1 pin(s) kept, not applied (their images are not in this run): ['CD000008.jpg']" in test_run.log
            and "1 pin kept, not applied in this run." in window.stitching_view.status.text())

    window.actions["whole_folder"].trigger()
    wait(window)
    whole = window.result
    assert whole.part_of == 0 and whole.pins == pins and len(whole.tile_ids) == 9
    assert sum(line.startswith("Aligned by hand: ") for line in whole.log) == 2
    assert np.abs(misplaced(whole.stitch.corrections, truth)).max() < 1.0
    assert load_cache(data, tmp_path / "user cache")[0].pins == pins
    pool.shutdown()
    window.close()


def test_align_by_hand_on_a_failed_run_and_an_image_not_stitched(tmp_path, monkeypatch):
    """A failed run shows its Stitching tab: Align by hand... works there, an image the stitching did not place shown
    at its stage position (or its pin's), and OK restarts from the stitching, never the calibration alone."""
    data = tmp_path / "data"
    records, truth = write_offset_grid(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args: None)
    window = make_window(tmp_path)
    write_settings(window)
    pool = ThreadPoolExecutor(2)
    monkeypatch.setattr(window, "kept_helpers", lambda: pool)
    window.open_folder(str(data))
    wait(window)
    corrections = window.result.stitch.corrections.copy()
    corrections[4] = np.nan
    failed = replace(window.result, moving=None, stitch=replace(window.result.stitch, corrections=corrections))
    window._job_failed("AnalysisFailed: Only 0 measured contact(s).", AnalysisFailed("Only 0", failed, {4: "why"}))
    assert window.failure is not None and window.result is failed

    style.setup()
    dialog = AlignDialog(failed, 4, None)
    texts = [dialog.list.item(n).text() for n in range(dialog.list.count())]
    assert dialog.stitched is None and dialog.offset.tolist() == [0.0, 0.0]  # at its stage position
    assert texts[0].endswith(", the stage position") and not any("where the stitching put it" in t for t in texts)
    assert any(np.linalg.norm(p - true_offset(truth)) < 1.0 for p in dialog.positions)
    dialog.close()
    again = AlignDialog(replace(failed, pins=[Pin("CD000004.jpg", (61.0, 0.0))]), 4, None)
    assert again.offset.tolist() == [61.0, 0.0]  # where its pin started it
    again.close()

    window.stitching_view.select(("tile", 4))
    assert window.stitching_view.align_button.isEnabled()
    monkeypatch.setattr(release_app, "AlignDialog", type("Accepted", (AlignDialog,), {"exec": lambda self: True}))
    window.stitching_view.align_button.click()
    wait(window)
    assert window.failure is None and window.result.pins == [Pin("CD000004.jpg", (0.0, 0.0))]
    assert "=== Redoing the calibration" not in log_of(window)
    pool.shutdown()
    window.close()
