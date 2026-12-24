"""Areas (docs/SPEC.md D190, D228): rectangles the user draws, the affine fitted on the contacts of each ticked area
alone and shown in the Registration tab, the Areas window, and their saving with the run. Synthetic contour folder of
test_analysis: 2 stripes x 3 images."""

import io
import json
import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtCore, QtWidgets

from affine_ransac.analysis import RANSAC_AFFINE, Settings
from affine_ransac.fitting.moving_window import moving_window_affine
from affine_ransac.geometry.affine import apply_affine
from affine_ransac.release import app as release_app, style
from affine_ransac.release.analysis import analyse_folder, calibrated_area, calibrated_areas, window_affine
from affine_ransac.release.areas import Area, area_between, in_areas, read_areas, write_areas
from affine_ransac.release.areas_dialog import AreasDialog
from affine_ransac.release.cache import load_cache, save_cache
from affine_ransac.release.views import RegistrationView, matrix_of
from affine_ransac.stitching import placement_corrections
from test_analysis import PITCH, write_contour_folder
from test_pipeline import frame_steps
from test_release import analysed_scan, make_window, wait
from test_release_store import assert_same_moving

LEFT = Area("Left edge", (-2000.0, 1300.0), (-2000.0, 7000.0))  # the left stripe's contacts (x up to ~1440)
TOP = Area("Top edge", (-2000.0, 5000.0), (4000.0, 7000.0))     # the top images of both stripes
NOWHERE = Area("Nowhere", (10000.0, 11000.0), (0.0, 1000.0))    # holds no contact
SPLIT = 1300.0  # nm: where two_fields' two parts meet
AREA_LEFT, AREA_RIGHT = Area("Left part", (-2000.0, 1200.0), (-2000.0, 7000.0)), \
    Area("Right part", (1400.0, 5000.0), (-2000.0, 7000.0))
LEFT_ERROR = np.array([[1e-3, 2e-3], [-2e-3, 5e-4]])  # affine errors of the two parts, on contacts µm apart
RIGHT_ERROR = np.array([[-2e-3, 0.0], [3e-3, 1e-3]])
ROW_Y = -1500.0 + 11 * PITCH  # one row of the folder's contacts
ONE_ROW = Area("One row", (-2000.0, 1200.0), (ROW_Y - 40, ROW_Y + 40))


def contour_run(folder):
    write_contour_folder(folder)
    with pytest.warns(UserWarning):
        return analyse_folder(folder, "contour CSV", Settings(), log=lambda line: None)


def test_an_area_holds_the_points_in_its_rectangle_and_is_kept_in_a_file(tmp_path):
    area = area_between("A", (300.0, -50.0), (-100.0, 200.0))  # corners in any order
    assert area.x_nm == (-100.0, 300.0) and area.y_nm == (-50.0, 200.0)
    points = np.array([[0.0, 0.0], [300.0, 200.0], [301.0, 0.0], [0.0, -51.0]])
    assert area.contains(points).tolist() == [True, True, False, False]  # edges included
    both = in_areas(points, [area, Area("B", (250.0, 400.0), (-100.0, 100.0))])
    assert both.shape == (4, 2) and both[2].tolist() == [False, True] and in_areas(points, []).shape == (4, 0)

    write_areas(tmp_path / "areas.json", [area, LEFT])
    assert read_areas(tmp_path / "areas.json") == [area, LEFT]
    (tmp_path / "other.json").write_text(json.dumps({"settings": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="not an areas file"):
        read_areas(tmp_path / "other.json")
    (tmp_path / "broken.json").write_text(json.dumps({"areas": [{"name": "A"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a list of areas"):
        read_areas(tmp_path / "broken.json")


def test_the_areas_are_saved_with_the_run_and_an_older_file_loads_with_none(tmp_path):
    result = contour_run(tmp_path)
    save_cache(result, tmp_path / "user")
    assert load_cache(tmp_path, tmp_path / "user")[0].areas == []
    result.areas = [LEFT, TOP]
    path = save_cache(result, tmp_path / "user", backup=False)
    assert load_cache(tmp_path, tmp_path / "user")[0].areas == [LEFT, TOP]

    with np.load(path) as arrays:  # a file saved before D190: no areas in its info
        content = {name: arrays[name] for name in arrays.files}
    info = json.loads(str(content["info"]))
    del info["areas"]
    content["info"] = np.array(json.dumps(info))
    with open(path, "wb") as f:
        np.savez_compressed(f, **content)
    assert load_cache(tmp_path, tmp_path / "user")[0].areas == []


def two_fields(k, local, mask):
    """Two parts of the mask with an affine error of their own each: left of x = SPLIT and right of it."""
    left = mask[:, 0] < SPLIT
    return np.where(left[:, None], mask @ LEFT_ERROR.T, mask @ RIGHT_ERROR.T + [30.0, -20.0])


def two_field_run(folder, **settings):
    """The contour test folder with two_fields, on both parts' contacts one affine cannot fit."""
    folder.mkdir(exist_ok=True)
    write_contour_folder(folder, sem_error=two_fields)
    with pytest.warns(UserWarning):
        return analyse_folder(folder, "contour CSV", replace(Settings(), **settings), log=lambda line: None)


@pytest.mark.parametrize("settings", [{}, {"moving_window_per_stripe": True}, {"calibration": RANSAC_AFFINE}],
                         ids=["moving window", "per stripe", "RANSAC"])
def test_an_area_is_calibrated_on_its_own_contacts_alone(tmp_path, settings):
    """D228: on a field whose two parts have different affine errors, each part's area is left with the noise only,
    where the run's calibration leaves several nm; the contacts outside have no error, the run stays as it was. An area
    holding every contact gives the run's own calibration to the last bit."""
    r = two_field_run(tmp_path, **settings)
    before = r.moving
    left, right = AREA_LEFT.contains(r.design_nm), AREA_RIGHT.contains(r.design_nm)
    assert min(left.sum(), right.sum()) > 100 and np.abs(r.moving.residuals[left | right]).max() > 3
    for area, inside in ((AREA_LEFT, left), (AREA_RIGHT, right)):
        m = calibrated_area(r, area)
        assert np.abs(m.residuals[inside]).max() < 0.6  # 0.1 nm noise per contact, and the stitching's
        assert np.isnan(m.residuals[~inside]).all() and (m.window[~inside] == -1).all() and (m.window[inside] >= 0).all()
        if "calibration" in settings:
            assert m.inliers[inside].mean() > 0.95 and not m.inliers[~inside].any() and len(m.models) == 1
    assert r.moving is before
    assert_same_moving(calibrated_area(r, Area("All", (-1e6, 1e6), (-1e6, 1e6))), r.moving)


def test_an_area_takes_the_same_windows_as_a_run_of_its_contacts(tmp_path):
    """The windows start at the area's own first contact: exactly the moving window on its contacts, nothing of the
    rest of the run. On a cell frame, whose edges are groups with windows of their own, an area over everything gives
    the run's own calibration to the last bit, one inside an edge only that edge's windows."""
    r = two_field_run(tmp_path / "csv", moving_window_um=2.0, moving_step_um=1.0)
    inside = AREA_LEFT.contains(r.design_nm)
    alone = moving_window_affine(r.sem_nm[inside], r.design_nm[inside], 2000.0, 1000.0, direction=[0.0, 1.0])
    m = calibrated_area(r, AREA_LEFT)
    np.testing.assert_array_equal(m.residuals[inside], alone.residuals)
    np.testing.assert_array_equal(m.centres_nm, alone.centres_nm)

    edges, _ = frame_steps(last=6)
    frame = analysed_scan(tmp_path / "frame", edges)
    assert len(set(frame.moving.group)) > 1
    assert_same_moving(calibrated_area(frame, Area("All", (-1e6, 1e6), (-1e6, 1e6))), frame.moving)
    middle = area_between("Middle", frame.centers[2] - 900, frame.centers[4] + 900)  # of the top edge, images 0 to 6
    edge = calibrated_area(frame, middle)
    assert set(edge.group) == {frame.group[3]} and (edge.direction == [1.0, 0.0]).all()


def test_an_area_without_enough_contacts_says_why(tmp_path):
    r = two_field_run(tmp_path)
    lines = []
    fits = calibrated_areas(r, [NOWHERE, AREA_LEFT, ONE_ROW], lines.append)
    assert fits[0] == "it holds 0 contacts, an affine needs 3"
    assert np.isfinite(fits[1].residuals).any()
    assert isinstance(fits[2], str) or np.isfinite(fits[2].residuals).any()  # contacts on one line: never an exception
    assert "!! Area Nowhere not calibrated: it holds 0 contacts, an affine needs 3" in lines
    ransac = replace(r, settings=replace(r.settings, calibration=RANSAC_AFFINE))
    said, = calibrated_areas(ransac, [ONE_ROW])  # every sample on one line: no model
    assert "no affine can be fitted on its contacts" in said


def test_the_registration_tab_shows_the_ticked_areas_after_their_own_affine(tmp_path):
    """None ticked at start: every contact with the run's errors, as before. Ticked: only the contacts in them, each
    area's errors after an affine fitted on it alone, one in two areas the mean of both; the summary names them and
    says so, and Map data holds what the maps show. A choice that leaves nothing is not taken, and the summary says why
    an area could not be calibrated."""
    style.setup()
    pg.mkQApp()
    result = two_field_run(tmp_path)
    result.areas = [AREA_LEFT, TOP, NOWHERE]
    view = RegistrationView(result, use_opengl=False)
    every = len(result.design_nm)
    assert view.areas.text() == "Areas: off" and view.areas.isEnabled() and len(view.error_nm) == every
    assert view.area_button.isHidden()  # no app to open the Areas window
    assert "fitted on every contact" in view.summary.text()

    left, top = AREA_LEFT.contains(result.design_nm), TOP.contains(result.design_nm)
    own_left, own_top = calibrated_area(result, AREA_LEFT).residuals, calibrated_area(result, TOP).residuals
    assert 0 < (left & top).sum() < top.sum() < every

    def shown(mask, errors):
        np.testing.assert_array_equal(view.design_nm, result.design_nm[mask])
        np.testing.assert_allclose(view.error_nm, errors[mask], atol=1e-9)

    view.areas.set_selected([0])
    shown(left, own_left)
    assert np.abs(view.error_nm).max() < 0.6 < np.abs(result.moving.residuals[left]).max()
    text = view.summary.text()
    assert view.areas.text() == "Areas: 1 of 3" and "of all 2 stripes in area Left part" in text
    assert "fitted on this area's contacts alone" in text and "fitted on every contact" not in text
    out = io.StringIO()
    view.write_map_data(out, ",")
    rows = np.loadtxt(io.StringIO(out.getvalue()), delimiter=",", skiprows=1)
    np.testing.assert_allclose(rows, np.column_stack([result.design_nm[left] / 1000, own_left[left]]), atol=1e-9)

    view.areas.set_selected([0, 1])
    both = np.where(np.isnan(own_left), own_top, np.where(np.isnan(own_top), own_left, (own_left + own_top) / 2))
    shown(left | top, both)
    assert "in areas Left part, Top edge" in view.summary.text()
    assert "fitted on the contacts of each of these areas alone" in view.summary.text()
    view.stripes.set_selected([1])  # and only the right stripe's
    shown((left | top) & view.in_stripe[:, 1], both)

    view.stripes.set_selected([0, 1])
    view.areas.set_selected([2])  # holds no contact: areas off, every contact shown
    shown(np.ones(every, bool), result.moving.residuals)
    assert view.areas.selected() == [] and "Area Nowhere not calibrated: it holds 0 contacts" in view.summary.text()
    view.stripes.set_selected([0, 1])
    assert "not calibrated" not in view.summary.text()  # said once

    view.areas.set_selected([1])
    view.set_areas([Area("Bottom", (-2000.0, 5000.0), (-2000.0, 1000.0)), TOP])  # the Areas window's OK
    assert view.areas.selected() == [1] and result.areas[0].name == "Bottom"  # still ticked by name
    shown(top, own_top)
    moved = replace(TOP, y_nm=(4000.0, 7000.0))  # its rectangle changed: calibrated again
    view.set_areas([moved])
    shown(moved.contains(result.design_nm), calibrated_area(result, moved).residuals)
    view.set_areas([])
    assert view.areas.text() == "Areas: none drawn" and not view.areas.isEnabled()
    shown(np.ones(every, bool), result.moving.residuals)
    view.close()

    old = replace(result, areas=[AREA_LEFT], observations=None)  # a run saved before D193
    view = RegistrationView(old, use_opengl=False)
    assert not view.areas.isEnabled() and "Restart the analysis" in view.areas.toolTip()
    view.close()


def test_the_summary_gives_each_ticked_areas_own_ransac_affine(tmp_path):
    style.setup()
    pg.mkQApp()
    result = two_field_run(tmp_path, calibration=RANSAC_AFFINE)
    result.areas = [AREA_LEFT, AREA_RIGHT]
    view = RegistrationView(result, use_opengl=False)
    view.areas.set_selected([0, 1])
    text = view.summary.text()
    assert "RANSAC affine, <b>fitted on the contacts of each of these areas alone</b>" in text
    for area, error in ((AREA_LEFT, LEFT_ERROR), (AREA_RIGHT, RIGHT_ERROR)):
        n = int(area.contains(result.design_nm).sum())
        own = text.split(f"RANSAC affine of {area.name}: ")[1].split("RANSAC affine of ")[0]
        assert f" of {n} contacts within 0.5 nm of it" in own
        magnification = float(own.split("Mx ")[1].split(" ppm")[0])
        assert magnification == pytest.approx(-error[0, 0] * 1e6, abs=60)  # the correction undoes the error
    assert np.abs(view.error_nm).max() < 0.6
    view.close()


def test_the_images_behind_the_maps_follow_the_areas_affine(tmp_path):
    """D198: a contact's image lies under its dot, off by the error shown. With an area ticked its tiles are placed by
    the area's affine, the tiles without a contact of it by the run's; unticked, all by the run's again."""
    pg.mkQApp()
    r = two_field_run(tmp_path)
    r.areas = [AREA_LEFT]
    view = RegistrationView(r, use_opengl=False)
    view.set_images([(np.full((8, 8), 128, np.uint8), (8, 8)) for _ in r.centers], show=True)
    items = view.backdrop.items[view.panels[0].map]
    places = lambda: np.array([matrix_of(item.transform()) for item in items])
    of_run = places()
    view.areas.set_selected([0])
    fit = calibrated_area(r, AREA_LEFT)
    own = {int(k) for k in np.unique(r.observations.tile[np.concatenate(
        [r.members[k] for k in np.flatnonzero(AREA_LEFT.contains(r.design_nm))])])}
    for k, (item, before) in enumerate(zip(items, of_run)):
        if k not in own:
            np.testing.assert_array_equal(matrix_of(item.transform()), before)
            continue
        assert not np.allclose(matrix_of(item.transform()), before, atol=1e-6)
        shift = placement_corrections(r.stitch.corrections, r.design_stitch.corrections)["mean"][0][k]
        at = item.mapToParent(QtCore.QPointF(4, 4))  # the image's centre
        expected = apply_affine(window_affine(fit, 0), (r.centers[k] + shift)[None])[0]
        np.testing.assert_allclose([at.x(), at.y()], (expected - view.origin) / 1000, atol=1e-9)
    assert own and len(own) < len(r.centers)
    view.areas.set_selected([])
    np.testing.assert_allclose(places(), of_run, atol=1e-12)
    view.close()


class Drag:
    """A left-button drag event on a view box, from `start` to `now` (scene positions)."""

    def __init__(self, start, now, finish):
        self.start, self.now, self.finish = start, now, finish

    def button(self):
        return QtCore.Qt.MouseButton.LeftButton

    def buttonDownScenePos(self):
        return self.start

    def scenePos(self):
        return self.now

    def isFinish(self):
        return self.finish

    def accept(self):
        pass


def drag(box, a_um, b_um, finish=True):
    """A drag in the Areas window's plot between two points in its data units (µm from its origin)."""
    to_scene = lambda p: box.mapViewToScene(QtCore.QPointF(*p))
    box.mouseDragEvent(Drag(to_scene(a_um), to_scene(b_um), finish))


def test_the_areas_window_draws_names_deletes_saves_and_loads_areas(tmp_path, monkeypatch):
    style.setup()
    pg.mkQApp()
    result = contour_run(tmp_path)
    result.areas = [LEFT]
    dialog = AreasDialog(result)
    dialog.show()
    pg.mkQApp().processEvents()
    assert dialog.areas() == [LEFT] and dialog.table.item(0, 1).text() == str(LEFT.contains(result.design_nm).sum())

    origin = dialog.origin  # whole µm
    panned = []
    with monkeypatch.context() as patch:  # not drawing: the drag is pyqtgraph's (a pan), no area
        patch.setattr(pg.ViewBox, "mouseDragEvent", lambda box, event, axis=None: panned.append(event))
        drag(dialog.box, (-1.0, 1.0), (2.0, 3.0))
    assert len(panned) == 1 and len(dialog.areas()) == 1
    dialog.draw_button.setChecked(True)
    drag(dialog.box, (2.0, 3.0), (-1.0, 1.0), finish=False)
    assert dialog.box.rubber.isVisible() and len(dialog.areas()) == 1
    drag(dialog.box, (2.0, 3.0), (-1.0, 1.0))
    drawn = dialog.areas()[1]
    assert not dialog.box.rubber.isVisible() and not dialog.draw_button.isChecked()  # one area per Draw area
    assert drawn.name == "Area 1" and dialog.labels[1].isVisible() and not dialog.labels[0].isVisible()  # selected
    assert drawn.x_nm == pytest.approx((origin[0] - 1000, origin[0] + 2000), abs=1e-6)
    assert drawn.y_nm == pytest.approx((origin[1] + 1000, origin[1] + 3000), abs=1e-6)
    assert dialog.table.item(1, 2).text() == f"{drawn.x_nm[0] / 1000:.2f} to {drawn.x_nm[1] / 1000:.2f}"

    dialog.table.item(1, 0).setText("Centre")
    assert dialog.areas()[1].name == "Centre" and dialog.labels[1].textItem.toPlainText() == "Centre"
    dialog.table.item(1, 0).setText("  ")  # an empty name keeps the one before
    assert dialog.areas()[1].name == "Centre"
    dialog.rois[1].setPos((0.0, 1.0))  # moved on the plot: the list follows
    assert dialog.table.item(1, 2).text() == f"{origin[0] / 1000:.2f} to {origin[0] / 1000 + 3:.2f}"

    write_areas(tmp_path / "saved.json", dialog.areas())
    dialog.table.selectRow(0)
    dialog.delete_selected()
    assert [a.name for a in dialog.areas()] == ["Centre"] and len(dialog.labels) == 1
    dialog.load_file(tmp_path / "saved.json")  # in place of those in the list
    assert [a.name for a in dialog.areas()] == ["Left edge", "Centre"]
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    (tmp_path / "bad.json").write_text("not json", encoding="utf-8")
    dialog.load_file(tmp_path / "bad.json")
    assert len(warnings) == 1 and [a.name for a in dialog.areas()] == ["Left edge", "Centre"]
    dialog.close()


def test_the_areas_are_saved_with_the_run_and_kept_by_a_restarted_analysis(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    write_contour_folder(data)
    window = make_window(tmp_path)
    window.open_folder(str(data))
    wait(window)
    view = window.registration_view
    assert not view.area_button.isHidden() and view.area_button.isEnabled()

    class Window:  # the Areas window, closed with OK
        def __init__(self, result, parent):
            pass

        def exec(self):
            return True

        def areas(self):
            return [LEFT, TOP]

        def deleteLater(self):
            pass
    monkeypatch.setattr(release_app, "AreasDialog", Window)
    window.edit_areas()
    assert window.busy and not view.area_button.isEnabled()  # saving them in the background
    wait(window)
    assert window.result.areas == [LEFT, TOP] and view.areas.text() == "Areas: off"
    assert load_cache(data, tmp_path / "user cache")[0].areas == [LEFT, TOP]
    assert "2 area(s) saved with the run" in window.log_view.toPlainText()

    window.restart()
    wait(window)
    assert window.registration_view is not view and window.result.areas == [LEFT, TOP]
    assert load_cache(data, tmp_path / "user cache")[0].areas == [LEFT, TOP]
    window.close()


def test_the_app_calibrates_a_ticked_area_in_the_background(tmp_path, monkeypatch):
    """A tick starts one job; the maps keep what they show until it is done. An area ticked meanwhile follows in a job
    of its own; Cancel leaves the area asked for unticked. Ticked again: at once. The other calibration keeps the ticks
    and calibrates the areas its way; an area whose rectangle changed is calibrated again after the areas are saved.
    The run file keeps the run's own calibration."""
    data = tmp_path / "data"
    data.mkdir()
    write_contour_folder(data, sem_error=two_fields)
    window = make_window(tmp_path)
    window.open_folder(str(data))
    wait(window)
    view, every = window.registration_view, len(window.result.design_nm)
    changed = [AREA_LEFT, AREA_RIGHT]

    class AreasWindow:  # the Areas window, closed with OK
        def __init__(self, result, parent):
            pass

        def exec(self):
            return True

        def areas(self):
            return list(changed)

        def deleteLater(self):
            pass
    monkeypatch.setattr(release_app, "AreasDialog", AreasWindow)
    window.edit_areas()
    wait(window)

    go, calibrated = threading.Event(), []

    def held(result, areas, log, progress):  # the job, held until the test lets it go on
        calibrated.append([area.name for area in areas])
        go.wait(30)
        progress(0.0, "held")  # where Cancel stops it
        return calibrated_areas(result, areas, log, progress)
    monkeypatch.setattr(release_app, "calibrated_areas", held)
    said = window.status.idle.text()
    view.areas.set_selected([0])
    assert window.busy and len(view.error_nm) == every  # as before until calibrated
    view.areas.set_selected([0, 1])  # ticked while the job runs
    go.set()
    wait(window)
    assert calibrated == [["Left part"], ["Right part"]] and view.areas.selected() == [0, 1]
    assert np.abs(view.error_nm).max() < 0.6 and len(view.error_nm) < every
    assert window.status.idle.text() == said and not window.status.idle.isHidden()  # the run's line, as before

    view.areas.set_selected([0])  # calibrated already: at once
    assert not window.busy and len(view.error_nm) == AREA_LEFT.contains(window.result.design_nm).sum()

    changed[1] = replace(AREA_RIGHT, y_nm=(-2000.0, 4000.0))
    window.edit_areas()  # the area not ticked changed: nothing to calibrate
    wait(window)
    assert len(calibrated) == 2
    go.clear()
    view.areas.set_selected([0, 1])
    window.cancel_job()
    go.set()
    wait(window)
    assert calibrated[2:] == [["Right part"]] and view.areas.selected() == [0]  # cancelled: not ticked
    assert len(view.error_nm) == AREA_LEFT.contains(window.result.design_nm).sum()

    window.choose("calibration", RANSAC_AFFINE)
    wait(window)
    view = window.registration_view
    assert window.result.settings.calibration == RANSAC_AFFINE and view.areas.selected() == [0]
    assert calibrated[3:] == [["Left part"]] and "RANSAC affine of Left part: " in view.summary.text()
    saved = load_cache(data, tmp_path / "user cache")[0]
    np.testing.assert_array_equal(saved.moving.residuals, window.result.moving.residuals)
    assert np.isfinite(saved.moving.residuals).all()  # the run's, not the area's

    changed[0] = replace(AREA_LEFT, y_nm=(-2000.0, 4000.0))
    window.edit_areas()  # the ticked area changed: saved, then calibrated again
    wait(window)
    assert calibrated[4:] == [["Left part"]]
    assert len(view.error_nm) == changed[0].contains(window.result.design_nm).sum()
    assert load_cache(data, tmp_path / "user cache")[0].areas == changed
    window.close()
