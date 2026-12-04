"""Areas (docs/SPEC.md D190): rectangles the user draws, the Registration tab's filter of the run's contacts by them,
the Areas window, and their saving with the run. Synthetic contour folder of test_analysis: 2 stripes x 3 images."""

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtCore, QtWidgets

from affine_ransac.analysis import Settings
from affine_ransac.release import app as release_app, style
from affine_ransac.release.analysis import analyse_folder
from affine_ransac.release.areas import Area, area_between, in_areas, read_areas, write_areas
from affine_ransac.release.areas_dialog import AreasDialog
from affine_ransac.release.cache import load_cache, save_cache
from affine_ransac.release.views import RegistrationView
from test_analysis import write_contour_folder
from test_release import make_window, wait

LEFT = Area("Left edge", (-2000.0, 1300.0), (-2000.0, 7000.0))  # the left stripe's contacts (x up to ~1440)
TOP = Area("Top edge", (-2000.0, 5000.0), (4000.0, 7000.0))     # the top images of both stripes
NOWHERE = Area("Nowhere", (10000.0, 11000.0), (0.0, 1000.0))    # holds no contact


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


def test_the_registration_tab_shows_the_contacts_of_the_ticked_areas(tmp_path):
    """None ticked at start: every contact, as before. Ticked: only the contacts in them (one in two areas belongs to
    both), the errors the run's own, the summary naming them. A choice that leaves nothing is not taken."""
    style.setup()
    pg.mkQApp()
    result = contour_run(tmp_path)
    result.areas = [LEFT, TOP, NOWHERE]
    view = RegistrationView(result, use_opengl=False)
    every = len(result.design_nm)
    assert view.areas.text() == "Areas: off" and view.areas.isEnabled() and len(view.error_nm) == every
    assert view.area_button.isHidden()  # no app to open the Areas window

    def shown(mask):
        np.testing.assert_array_equal(view.design_nm, result.design_nm[mask])
        np.testing.assert_array_equal(view.error_nm, result.moving.residuals[mask])  # not fitted again

    left, top = LEFT.contains(result.design_nm), TOP.contains(result.design_nm)
    assert 0 < (left & top).sum() < top.sum() < every
    view.areas.set_selected([0])
    shown(left)
    assert view.areas.text() == "Areas: 1 of 3" and "of all 2 stripes in area Left edge" in view.summary.text()
    view.areas.set_selected([0, 1])
    shown(left | top)
    assert "in areas Left edge, Top edge" in view.summary.text()
    view.stripes.set_selected([1])  # and only the right stripe's
    shown((left | top) & view.in_stripe[:, 1])

    view.stripes.set_selected([0, 1])
    view.areas.set_selected([2])  # holds no contact: areas off, every contact shown
    shown(np.ones(every, bool))
    assert view.areas.selected() == [] and "areas off" in view.summary.text()

    view.areas.set_selected([1])
    view.set_areas([Area("Bottom", (-2000.0, 5000.0), (-2000.0, 1000.0)), TOP])  # the Areas window's OK
    assert view.areas.selected() == [1] and result.areas[0].name == "Bottom"  # still ticked by name
    shown(top)
    view.set_areas([])
    assert view.areas.text() == "Areas: none drawn" and not view.areas.isEnabled()
    shown(np.ones(every, bool))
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
