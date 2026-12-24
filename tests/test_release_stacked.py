"""View > Maps one above the other (docs/SPEC.md D197): the Registration and Contact size maps side by side, as before,
or one above the other, switched by the user. Synthetic contour-CSV scans of test_release: a wide field (rows raster,
3 rows of 45 images, ~15 x wider than high) and a tall one (vertical serpentine, 3 stripes of 15 images)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from affine_ransac.analysis import HORIZONTAL_LS, ContactSizes
from affine_ransac.release import app as release_app, style
from affine_ransac.release.areas import Area
from affine_ransac.release.horizontal_ls import LINE, SPACE, LineSpaceCD
from affine_ransac.release.views import ContactSizeTab, ContactSizeView, LineSpaceCDView, RegistrationView
from test_pipeline import serpentine_steps
from test_release import analysed_scan, make_window, row_steps, wait, write_scan_folder


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The wide and the tall synthetic runs, analysed once for the module."""
    folder = tmp_path_factory.mktemp("stacked")
    return {"wide": analysed_scan(folder / "wide", row_steps(3, 45)),
            "tall": analysed_scan(folder / "tall", serpentine_steps(3, 15))}


def sizes_for(result) -> ContactSizes:
    sem = np.random.default_rng(0).normal(100, 1, (len(result.design_nm), 3))
    return ContactSizes(sem, sem - 1, 0.0)


def wait_drawn():
    """Long enough for the maps' 50 ms redraw timer and the layout to settle."""
    end = QtCore.QDeadlineTimer(200)
    while not end.hasExpired():
        QtWidgets.QApplication.processEvents()


def ranges(plots) -> list[tuple]:
    """Of every plot: its x and y range (µm, 3 decimals) and its view box's width and height (px)."""
    return [tuple(round(float(v), 3) for v in (*p.vb.viewRange()[0], *p.vb.viewRange()[1]))
            + (int(p.vb.width()), int(p.vb.height())) for p in plots]


def assert_pinned(found: list[tuple], pinned: list[tuple]):
    assert len(found) == len(pinned)
    for got, want in zip(found, pinned):
        np.testing.assert_allclose(got[:4], want[:4], atol=2e-3)
        assert got[4:] == want[4:]


# Side by side, as at c37cc02 (before D197), the views alone at 1600 x 900 (offscreen, this PC's test fonts): x and y
# range (µm) and view box size (px) of each map. Registration: every map the same.
REGISTRATION = {
    ("wide", "start"): (-2.77, 3.098, -3.652, 4.372, 464, 635),
    ("wide", "view all"): (-2.786, 3.114, -3.652, 4.372, 466, 635),
    ("wide", "columns"): (-4.122, 4.45, -3.652, 4.372, 487, 456),
    ("tall", "start"): (-14.81, 13.93, -19.452, 19.852, 464, 635),
    ("tall", "view all"): (-14.81, 13.93, -19.452, 19.852, 464, 635),
    ("tall", "columns"): (-21.303, 20.423, -19.452, 19.852, 484, 456),
}
CONTACT_SIZE = {
    ("wide", "start"): [(-66.84, 67.168, -44.372, 45.092, 1077, 719)],
    ("wide", "two maps"): [(-23.996, 24.324, -44.372, 45.092, 388, 719), (-22.375, 22.703, -44.372, 45.092, 362, 719)],
    ("wide", "view all"): [(-64.325, 64.653, -122.541, 123.261, 377, 719),
                           (-64.535, 64.863, -132.447, 133.167, 350, 719)],
    ("tall", "start"): [(-32.916, 32.036, -21.306, 21.706, 1086, 719)],
    ("tall", "two maps"): [(-12.282, 11.402, -21.306, 21.706, 396, 719), (-11.525, 10.645, -21.306, 21.706, 370, 719)],
    ("tall", "view all"): [(-12.027, 11.147, -20.845, 21.245, 396, 719), (-11.287, 10.407, -20.845, 21.245, 370, 719)],
}


def shown(view, size=(1600, 900)):
    view.resize(*size)
    view.show()
    wait_drawn()
    return view


@pytest.mark.parametrize("field", ["wide", "tall"])
def test_side_by_side_the_maps_show_what_they_showed_before_the_switch(runs, field):
    """Off (the default), every view range and map size is that of the code before D197: the Registration tab's
    start view and View All fit the height only (D117), also after ticking the means per column; the Contact size
    tab's start view, a second map ticked, View All. Switched on and off again: the same (the start view, or View
    All)."""
    style.setup()
    pg.mkQApp()
    result = runs[field]
    view = shown(RegistrationView(result, use_opengl=False))
    maps = [panel.map for panel in view.panels]
    assert not view.stacked
    assert_pinned(ranges(maps), [REGISTRATION[field, "start"]] * 3)
    view.set_stacked(True)
    wait_drawn()
    view.set_stacked(False)
    wait_drawn()
    assert_pinned(ranges(maps), [REGISTRATION[field, "start"]] * 3)  # on and off again: as before
    maps[1].vb.scaleBy((0.5, 0.5))  # a zoom with the mouse, then View All
    maps[1].vb.sigRangeChangedManually.emit([True, True])
    wait_drawn()
    maps[1].vb.menu.viewAll.trigger()
    wait_drawn()
    assert_pinned(ranges(maps), [REGISTRATION[field, "view all"]] * 3)
    view.columns_box.setChecked(True)
    wait_drawn()
    assert_pinned(ranges(maps), [REGISTRATION[field, "columns"]] * 3)
    view.close()

    view = shown(ContactSizeView(result.design_nm, sizes_for(result), use_opengl=False))
    maps = [panel.map for panel, _, _ in view.maps]
    assert_pinned(ranges(maps[:1]), CONTACT_SIZE[field, "start"])
    view.show_boxes[1].setChecked(True)
    wait_drawn()
    assert_pinned(ranges(maps[:2]), CONTACT_SIZE[field, "two maps"])
    maps[1].vb.menu.viewAll.trigger()
    wait_drawn()
    assert_pinned(ranges(maps[:2]), CONTACT_SIZE[field, "view all"])
    view.set_stacked(True)
    wait_drawn()
    view.set_stacked(False)  # on and off again: as before (View All: every contact again, D197)
    wait_drawn()
    assert_pinned(ranges(maps[:2]), CONTACT_SIZE[field, "view all"])
    view.close()


PADDED = 1.21  # View All of a Contact size or L/S CD map: the field and pyqtgraph's padding


def assert_whole_field(plots, low, high, most=1.01):
    """Every plot shows the whole field, filling its view box one way (equal x and y scales) up to `most` times
    (View All of a Contact size or L/S CD map leaves pyqtgraph's padding, up to a tenth on each side)."""
    for plot in plots:
        (x0, x1), (y0, y1) = plot.vb.viewRange()
        pixel = (x1 - x0) / plot.vb.width()
        assert x0 <= low[0] + pixel and x1 >= high[0] - pixel and y0 <= low[1] + pixel and y1 >= high[1] - pixel
        assert min((x1 - x0) / (high[0] - low[0]), (y1 - y0) / (high[1] - low[1])) < most
        assert (x1 - x0) / plot.vb.width() == pytest.approx((y1 - y0) / plot.vb.height(), rel=1e-6)  # equal scales


def assert_one_above_the_other(plots):
    """Each map across the figure below the one before, all of the same width and left edge."""
    rects = [plot.vb.sceneBoundingRect() for plot in plots]
    for above, below in zip(rects, rects[1:]):
        assert above.bottom() < below.top()
        assert below.left() == pytest.approx(above.left(), abs=1) and below.width() == pytest.approx(above.width(),
                                                                                                    abs=1)


def test_stacked_the_registration_maps_show_the_whole_field(runs):
    """On, the dr, dx and dy maps lie one above the other, each across the figure with its mean per row on its right
    and its range boxes under that; at start, after View All, after ticking the means per column (right below
    each map) and after a resize, every map shows the whole field, wide as it is; a zoom in one shows in all."""
    style.setup()
    pg.mkQApp()
    result = runs["wide"]
    view = shown(RegistrationView(result, use_opengl=False, stacked=True))
    maps = [panel.map for panel in view.panels]
    low, high = view.extent()
    assert np.ptp(view.position_um[:, 0]) > 12 * np.ptp(view.position_um[:, 1])  # ~15 x wider than high
    assert_one_above_the_other(maps)
    assert maps[0].vb.width() > 0.6 * view.figure.width()  # across the figure
    assert_whole_field(maps, low, high)
    for panel, boxes in zip(view.panels, view.row_ranges):
        beside, rows = panel.map.vb.sceneBoundingRect(), panel.rows.vb.sceneBoundingRect()
        assert rows.left() > beside.right() and rows.top() == pytest.approx(beside.top(), abs=1)
        under = view.figure.mapFromScene(panel.rows.sceneBoundingRect()).boundingRect()
        assert abs(boxes.y() - under.bottom()) <= 4  # its range boxes just below its mean per row
    assert not any(panel.columns.isVisible() for panel in view.panels)  # hidden until ticked (D118)

    maps[2].vb.scaleBy((0.25, 0.25))  # a zoom with the mouse: every map follows (link_views)
    maps[2].vb.sigRangeChangedManually.emit([True, True])
    wait_drawn()
    for plot in maps[:2]:  # the same centre and scale
        (x0, x1), (y0, y1) = plot.vb.viewRange()
        (u0, u1), (v0, v1) = maps[2].vb.viewRange()
        assert (x0 + x1) / 2 == pytest.approx((u0 + u1) / 2, abs=1e-3) and (y0 + y1) / 2 == pytest.approx(
            (v0 + v1) / 2, abs=1e-3)
        assert (x1 - x0) / plot.vb.width() == pytest.approx((u1 - u0) / maps[2].vb.width(), rel=0.02)
    assert not view.fitted
    maps[0].vb.menu.viewAll.trigger()
    wait_drawn()
    assert_whole_field(maps, low, high)

    view.columns_box.setChecked(True)
    wait_drawn()
    assert all(panel.columns.isVisible() for panel in view.panels)
    for panel in view.panels:  # right below its map, aligned with it
        beside, below = panel.map.vb.sceneBoundingRect(), panel.columns.vb.sceneBoundingRect()
        assert beside.bottom() < below.top() and below.left() == pytest.approx(beside.left(), abs=1)
    assert_one_above_the_other(maps)
    assert_whole_field(maps, low, high)
    view.resize(1400, 1000)
    wait_drawn()
    assert_whole_field(maps, low, high)
    view.columns_box.setChecked(False)
    wait_drawn()
    assert_whole_field(maps, low, high)
    view.close()


def test_stacked_the_contact_size_maps_show_the_whole_field(runs):
    """On, the ticked maps lie one above the other, each across the figure with its mean per row and its colour bar
    on its right; at start, after ticking a second and a third map, after View All, after ticking the means per
    column and after unticking a map, every map shown shows the whole field."""
    style.setup()
    pg.mkQApp()
    result = runs["wide"]
    view = shown(ContactSizeView(result.design_nm, sizes_for(result), use_opengl=False, stacked=True))
    low, high = view.position_um.min(axis=0), view.position_um.max(axis=0)
    shown_maps = lambda: [view.maps[k][0].map for k in view.in_layout]
    assert view.in_layout == [0]
    assert_whole_field(shown_maps(), low, high, PADDED)
    for k in (1, 2):
        view.show_boxes[k].setChecked(True)
        wait_drawn()
        assert view.in_layout == list(range(k + 1))
        assert_one_above_the_other(shown_maps())
        assert_whole_field(shown_maps(), low, high, PADDED)
    for panel, _, bar in view.maps:
        assert panel.rows.vb.sceneBoundingRect().left() > panel.map.vb.sceneBoundingRect().right()
        assert bar.sceneBoundingRect().left() > panel.rows.vb.sceneBoundingRect().right()
    view.maps[1][0].map.vb.menu.viewAll.trigger()
    wait_drawn()
    assert_whole_field(shown_maps(), low, high, PADDED)
    view.columns_box.setChecked(True)
    wait_drawn()
    assert_whole_field(shown_maps(), low, high, PADDED)
    for k in view.in_layout:  # its mean per column right below it
        panel = view.maps[k][0]
        assert panel.columns.isVisible() and panel.columns.vb.sceneBoundingRect().top() > \
            panel.map.vb.sceneBoundingRect().bottom()
    view.show_boxes[0].setChecked(False)
    wait_drawn()
    assert view.in_layout == [1, 2]
    assert_whole_field(shown_maps(), low, high, PADDED)
    view.close()


def test_the_ls_cd_map_shows_the_whole_field_with_the_switch_on(runs):
    """The L/S CD tab has one map, across the figure either way: with the switch on, its start view and View All
    show the whole field in both directions."""
    style.setup()
    pg.mkQApp()
    result = runs["wide"]
    band = np.where(np.arange(len(result.design_nm)) % 2, LINE, SPACE)
    cds = LineSpaceCD(np.full((len(band), 3), 40.0), np.full(len(band), 40.0), band)
    ls_run = replace(result, kind="images", settings=replace(result.settings, pattern=HORIZONTAL_LS),
                     line_space_cd=cds)
    tab = ContactSizeTab(ls_run, use_opengl=False, stacked=True)
    assert isinstance(tab.view, LineSpaceCDView)
    shown(tab)
    low, high = tab.view.position_um.min(axis=0), tab.view.position_um.max(axis=0)
    assert_whole_field([tab.view.plot], low, high, PADDED)
    tab.view.plot.vb.scaleBy((0.25, 0.25))
    tab.view.plot.vb.menu.viewAll.trigger()
    wait_drawn()
    assert_whole_field([tab.view.plot], low, high, PADDED)
    tab.set_stacked(False)  # nothing to place again
    tab.close()


def copied_image(view) -> QtGui.QImage:
    """Copy image > Whole figure of a view, from the clipboard."""
    button = next(b for b in view.findChildren(QtWidgets.QPushButton) if b.text() == "Copy image")
    button.menu().aboutToShow.emit()
    next(a for a in button.menu().actions() if a.text() == "Whole figure").trigger()
    return QtWidgets.QApplication.clipboard().image()


def drawn_in(image, figure, plot, low, high) -> float:
    """The share of the field (low to high, the plot's µm) on a map, in an image of the figure at 2x, that is
    coloured (not white or grey)."""
    corners = QtCore.QRectF(plot.vb.mapViewToScene(QtCore.QPointF(*low)),
                            plot.vb.mapViewToScene(QtCore.QPointF(*high))).normalized()
    rect = figure.mapFromScene(corners).boundingRect()
    pixels = [image.pixelColor(2 * x, 2 * y) for x in range(rect.left() + 2, rect.right() - 2, 7)
              for y in range(rect.top() + 2, rect.bottom() - 2, 3)]
    return np.mean([color.saturation() > 60 for color in pixels])


def test_copy_image_of_a_stacked_tab_is_the_stacked_figure(runs):
    """Copy image > Whole figure gives the figure as laid out: stacked, the maps one above the other, each drawn
    across its own place in the image."""
    style.setup()
    pg.mkQApp()
    result = runs["wide"]
    view = shown(RegistrationView(result, use_opengl=False, stacked=True))
    image = copied_image(view)
    assert (image.width(), image.height()) == (2 * view.figure.viewport().width(), 2 * view.figure.viewport().height())
    low, high = view.extent()
    shares = [drawn_in(image, view.figure, panel.map, low, high) for panel in view.panels]
    assert shares[0] > 0.05 and min(shares[1:]) > 0.5  # arrows, and the dx and dy colours, on each map's field
    figure, graphs = view.shown_graphs()
    dx_map = style.render_graph(figure, dict(graphs)["dx map"])  # one graph: the map with its colour bar
    assert dx_map.height() < image.height() / 2  # one row of the figure
    view.close()

    view = shown(ContactSizeView(result.design_nm, sizes_for(result), use_opengl=False, stacked=True))
    for box in view.show_boxes[1:]:
        box.setChecked(True)
    wait_drawn()
    image = copied_image(view)
    low, high = view.position_um.min(axis=0), view.position_um.max(axis=0)
    assert all(drawn_in(image, view.figure, view.maps[k][0].map, low, high) > 0.5 for k in view.in_layout)
    view.close()


def test_the_switch_rearranges_the_tabs_at_once_and_keeps_what_is_set(tmp_path, monkeypatch):
    """View > Maps one above the other, off at the first start: switching places the maps of the tabs shown again,
    the same views (nothing run, read or drawn anew), with everything set on them kept: stripes, areas, values,
    cell, arrow scale, colour scale, means per column, a mean per row's range; the ticked maps, SEM − design; the
    Stitching tab's placement and layers. Remembered by a new window, and the next run's tabs are laid out so."""
    folder = tmp_path / "scan"
    write_scan_folder(folder, row_steps(3, 6))  # several rows, inner images with 8 neighbours
    window = make_window(tmp_path)
    window.size_action.setChecked(True)
    assert not window.stack_action.isChecked() and window.stack_action.text() == "&Maps one above the other"
    window.open_folder(str(folder))
    wait(window)
    window.resize(1600, 900)
    window.show()
    reg, stitching = window.registration_view, window.stitching_view
    assert not reg.stacked
    window.show_sizes(sizes_for(window.result))
    sizes = window.size_tab.view

    reg.set_areas([Area("Left", (-1e6, 3000.0), (-1e6, 1e6))])
    reg.areas.set_selected([0])
    wait(window)  # calibrated on its own (D228)
    reg.stripes.set_selected([0, 1])
    reg.values.setCurrentIndex(1)
    reg.cell.setValue(0.5)
    reg.arrow_scale.setValue(123)
    reg.color_bar.setLevels((-0.3, 0.3))
    reg.columns_box.setChecked(True)
    reg.row_ranges[1].boxes[0].setValue(-2.0)
    reg.row_ranges[1].boxes[1].setValue(2.0)
    sizes.show_boxes[2].setChecked(True)
    sizes.difference_button.setChecked(True)
    sizes.columns_box.setChecked(True)
    stitching.placement.setCurrentIndex(1)
    layer = next(iter(stitching.boxes.values()))
    layer.setChecked(not layer.isChecked())

    def state():
        return (reg.areas.selected(), reg.stripes.selected(), reg.values.currentIndex(), reg.cell.value(),
                reg.arrow_scale.value(), tuple(reg.color_bar.levels()), reg.columns_box.isChecked(),
                [box.value() for box in reg.row_ranges[1].boxes], reg.row_ranges[1].auto.isChecked(),
                sizes.in_layout, sizes.difference_button.isChecked(), sizes.columns_box.isChecked(),
                stitching.placement.currentIndex(), layer.isChecked(), reg.summary.text())
    before = state()
    tabs = window.tabs
    window.stack_action.setChecked(True)
    wait_drawn()
    assert window.tabs is tabs and window.registration_view is reg and window.size_tab.view is sizes
    assert window.stitching_view is stitching and not window.busy
    assert reg.stacked and sizes.stacked and state() == before
    assert_one_above_the_other([panel.map for panel in reg.panels])
    window.tabs.setCurrentWidget(window.size_tab)  # a tab not shown is laid out when it is
    wait_drawn()
    assert_one_above_the_other([sizes.maps[k][0].map for k in sizes.in_layout])
    assert window.preferences.value("maps_stacked") == "true"
    assert release_app.MaskRegWindow(window.preferences,
                                     cache_dir=str(tmp_path / "user cache")).stack_action.isChecked()  # remembered

    window.stack_action.setChecked(False)
    wait_drawn()
    assert not reg.stacked and state() == before
    assert reg.panels[1].map.vb.sceneBoundingRect().left() > reg.panels[0].map.vb.sceneBoundingRect().right()

    window.stack_action.setChecked(True)
    window.restart()  # the next run's tabs: one above the other
    wait(window)
    assert window.registration_view is not reg and window.registration_view.stacked
    assert window.size_tab.stacked
    window.close()
