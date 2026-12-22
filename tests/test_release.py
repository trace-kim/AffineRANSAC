"""The released analyzer (affine_ransac.release), on synthetic folders, without a display."""

import csv
import os
import re
import signal

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

import time
from dataclasses import replace

import cv2
import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from affine_ransac.analysis import HORIZONTAL_LS, ONE_BY_ONE, ContactSizes, Settings, contrast_summary, settings_for
from affine_ransac.io.sem_image import load_sem_image
from affine_ransac.pipeline import process_tile
from affine_ransac.registration import largest_ramp, noise_sigma, row_means
from affine_ransac.release import app as release_app, style
from affine_ransac.geometry.affine import apply_affine
from affine_ransac.release.analysis import (DEFAULTS, PARAMETERS, AnalysisFailed, analyse_folder, measure_contact_sizes,
                                           read_contours, read_design_images, read_display_images, tile_affines,
                                           window_affine)
from affine_ransac.release.app import MaskRegWindow
from affine_ransac.release.cache import BACKUPS, CACHE_NAME, cache_paths, load_cache, save_cache
from affine_ransac.release.views import (NEEDS_TILES, NOT_IMAGES, ContactSizeTab, ContactSizeView, RegistrationView,
                                         StitchingView)
from affine_ransac.stitching import placement_corrections
from test_analysis import FOV, IMAGE_SETTINGS, PITCH, STAGE, write_contour_folder, write_image_folder


def test_contour_folder_gives_the_stitching_and_the_moving_window_error(tmp_path):
    write_contour_folder(tmp_path)
    steps, lines = [], []
    with pytest.warns(UserWarning):  # the measuring tool's summary table, left out
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lines.append,
                                progress=lambda fraction, stage: steps.append(fraction))

    # The SEM tiles sit at nominal + STAGE: stitching takes it out (up to the mean, the gauge).
    np.testing.assert_allclose(result.stitch.corrections, STAGE - STAGE.mean(axis=0), atol=0.2)
    assert result.moving.residuals.shape == result.design_nm.shape
    assert np.abs(result.moving.residuals).max() < 1.0  # only the 0.1 nm noise is left
    assert steps == sorted(steps) and steps[-1] == 1.0
    assert lines[0] == "6 files, " + lines[0].split(", ")[1] and result.image_paths == []


def test_the_release_stitches_image_by_image_on_request(tmp_path):
    """D133: the stitching method image by image places every tile where all its overlaps agree; where the stage
    errors are small it finds the same corrections, and its overlaps are checked against its own placement."""
    write_contour_folder(tmp_path)
    lines = []
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", replace(Settings(), stitch_method="image by image"),
                                log=lines.append)

    np.testing.assert_allclose(result.stitch.corrections, STAGE - STAGE.mean(axis=0), atol=0.2)
    assert "Stitching method: image by image (all 6 images placed image by image)" in lines
    assert result.slipped == [] and len(result.stitch.unplaced) == 0
    assert any(line.startswith("SEM overlaps where the stitching placed their images: ") for line in lines)  # D137
    assert "overlap_tolerance_nm" in PARAMETERS["contour CSV"] and "overlap_tolerance_nm" in PARAMETERS["images"]

    (tmp_path / "images").mkdir()
    records = write_image_folder(tmp_path / "images")  # each tile matched to its design, following the stitching
    plain = analyse_folder(tmp_path / "images", "images", IMAGE_SETTINGS, records, log=lambda line: None)
    by_image = analyse_folder(tmp_path / "images", "images", replace(IMAGE_SETTINGS, stitch_method="image by image"),
                              records, log=lambda line: None)
    assert len(by_image.design_nm) == len(plain.design_nm)
    np.testing.assert_allclose(by_image.moving.residuals, plain.moving.residuals, atol=0.05)


def test_the_release_stitches_by_fingerprint_on_request(tmp_path):
    """D144: the stitching method fingerprint places the images one at a time, each at the whole-pitch shift (offsets
    up to max_match_nm, here beyond the pitch) whose pairs fit best: the contacts lie up to 1 nm off the design grid
    (the same in every image, as a mask's placement errors), more than the 0.1 nm noise. The log says how it chose."""
    placement_errors = np.random.default_rng(1).normal(0, 0.7, (64, 64, 2))  # per contact of the lattice, nm

    def on_the_mask(k, local, mask):  # each contact's own error, whichever image sees it
        column, row = np.round((mask + 1500) / PITCH).astype(int).T
        return placement_errors[column, row]
    write_contour_folder(tmp_path, sem_error=on_the_mask)
    lines = []
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", replace(Settings(), stitch_method="fingerprint",
                                                                 max_match_nm=300.0), log=lines.append)

    np.testing.assert_allclose(result.stitch.corrections, STAGE - STAGE.mean(axis=0), atol=0.2)
    assert "Stitching method: fingerprint (all 6 images placed image by image)" in lines
    assert any(line.startswith("Fingerprint, SEM: of 5 images placed against others, 5 chosen by the residual of "
                               "their pairs, 0 by the contacts paired, 0 tied") for line in lines)
    assert result.slipped == [] and any(line.endswith("where another shift fits clearly better (or fits as well and "
                                                      "pairs clearly more)") for line in lines)


def test_the_error_is_measured_minus_design(tmp_path):
    """A contact measured +5 nm in x of where the design puts it has dx = +5 nm (no affine: raw error)."""
    def bump(k, local, mask):
        error = np.zeros_like(mask)
        error[np.all(np.abs(mask - [1300.0, 2600.0]) < 70, axis=1), 0] = 5.0  # a few contacts, mid-field
        return error
    write_contour_folder(tmp_path, sem_error=bump)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    bumped = np.all(np.abs(result.design_nm - [1300.0, 2600.0]) < 70, axis=1)
    assert bumped.any()
    assert np.all(result.moving.residuals[bumped, 0] > 3.0)


def test_the_moving_window_can_be_fitted_per_stripe(tmp_path):
    """D123: with moving_window_per_stripe every image is corrected by the windows of its own stripe (here one window
    per stripe: the field is shorter than a window), kept when saved, and the Registration tab says so."""
    def drift(k, local, mask):  # the stripes measured at different times: each its own x scale (tiles 0-2: left)
        scale, centre = (300e-6, 0.0) if k < 3 else (-300e-6, 2600.0)
        return np.column_stack([scale * (mask[:, 0] - centre), np.zeros(len(mask))])
    write_contour_folder(tmp_path, sem_error=drift)
    lines = []
    with pytest.warns(UserWarning):
        together = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    with pytest.warns(UserWarning):
        apart = analyse_folder(tmp_path, "contour CSV", replace(Settings(), moving_window_per_stripe=True),
                               log=lines.append)

    assert together.moving.stripe.size == 0 and apart.moving.stripe.tolist() == [0, 1]
    assert "Moving-window affine per stripe: 2 windows in 2 stripe(s)" in lines
    # one affine for both stripes leaves their x scales (0.26 nm rms); one per stripe leaves the 0.1 nm noise
    assert np.sqrt((together.moving.residuals[:, 0] ** 2).mean()) > 0.2
    assert np.sqrt((apart.moving.residuals ** 2).mean(axis=0)).max() < 0.11
    save_cache(apart, tmp_path / "user")
    loaded, _ = load_cache(tmp_path, tmp_path / "user")
    np.testing.assert_array_equal(loaded.moving.stripe, apart.moving.stripe)
    pg.mkQApp()
    view = RegistrationView(loaded, use_opengl=False)
    assert "fitted per stripe, every image by its own stripe's windows" in view.summary.text()
    assert view.show_band.isHidden() and view.show_label.isHidden()  # lines and spaces: horizontal L/S only (D186)
    view.close()


def twist(k, local, mask):
    """A distortion the same in every image and not affine: up to 2.4 nm at the image corners."""
    t = 1.2e-6 * local[:, 0] * local[:, 1]
    return np.column_stack([t, t])


def test_the_in_image_correction_removes_a_distortion_shared_by_all_images(tmp_path):
    """D141: a distortion the same in every image and not affine (twist) stays in the moving-window error (no window
    affine follows it from tile to tile); with in_image_correction the formula of order 3 (the twist is one of its
    terms, D145) is removed before the stitching, only the 0.1 nm noise is left, the run keeps its map and the
    Registration tab says so. A parameter of both kinds of folder in the release only."""
    write_contour_folder(tmp_path, sem_error=twist)
    lines = []
    with pytest.warns(UserWarning):
        plain = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    with pytest.warns(UserWarning):
        corrected = analyse_folder(tmp_path, "contour CSV", replace(Settings(), in_image_correction=True),
                                   log=lines.append)

    assert plain.intrafield is None and np.sqrt((plain.moving.residuals ** 2).mean()) > 0.5
    assert np.sqrt((corrected.moving.residuals ** 2).mean(axis=0)).max() < 0.11
    assert corrected.intrafield.images == 6 and 2.0 < np.abs(corrected.intrafield.shift_nm).max() < 2.6
    assert any(line.startswith("In-image correction: formula of order 3 from 6 of 6 images, up to ") for line in lines)
    save_cache(corrected, tmp_path / "user")
    loaded, _ = load_cache(tmp_path, tmp_path / "user")
    np.testing.assert_array_equal(loaded.intrafield.shift_nm, corrected.intrafield.shift_nm)
    assert loaded.intrafield.images == 6 and loaded.settings.in_image_correction
    pg.mkQApp()
    view = RegistrationView(loaded, use_opengl=False)
    assert "Error = measured (SEM, in-image distortion removed) − design" in view.summary.text()
    view.close()
    for kind in ("contour CSV", "images"):
        assert {"in_image_correction", "in_image_order"} <= set(PARAMETERS[kind])
        assert "in_image_correction" not in settings_for(kind)  # the research app always computes both


def test_without_image_centres_the_in_image_correction_is_left_out(tmp_path):
    write_contour_folder(tmp_path, local_columns=False)
    lines = []
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", replace(Settings(), in_image_correction=True),
                                log=lines.append)
    assert result.intrafield is None and result.moving is not None
    assert ("!! No image centres (contour CSVs without DesignX, DesignY): the in-image correction is left out"
            in lines)


def test_load_contours_gives_the_centres_of_an_in_image_corrected_run(tmp_path):
    """The run stitched its centres with the map removed: found again from the images, they are the run's once the
    map is removed from them too (no !!), while the contours stay where the detection put them. Control: the same
    run without its map is flagged (the check sees the map)."""
    from test_pipeline import ERRORS, FOV as IMAGE_FOV, LATTICE, NOMINAL as IMAGE_NOMINAL, SIZE, render_tile
    records = write_image_folder(tmp_path)
    for k, record in enumerate(records):  # every image distorted the same way (twist: ~0.16 nm at its corners)
        center = IMAGE_NOMINAL[k] + ERRORS[k]
        image = render_tile(LATTICE + twist(k, LATTICE - center, LATTICE), center, IMAGE_FOV, SIZE, seed=k)
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(record.image_path))
    result = analyse_folder(tmp_path, "images", replace(IMAGE_SETTINGS, in_image_correction=True), records,
                            log=lambda line: None)
    lines, without_map = [], []
    c = read_contours(result, log=lines.append)
    read_contours(replace(result, intrafield=None), log=without_map.append)

    assert result.intrafield is not None and lines == []
    assert any(line.startswith("!! The contours of ") for line in without_map)
    moved = [np.abs(c.refined_centres[c.tile == k] + result.centers[k] - result.sem_points[k]).max() for k in range(4)]
    assert min(moved) > 0  # the run's centres are not the detection's


def test_image_folder_reports_progress_per_tile_and_keeps_the_image_paths(tmp_path):
    records = write_image_folder(tmp_path)
    stages = []
    result = analyse_folder(tmp_path, "images", IMAGE_SETTINGS, records, log=lambda line: None,
                            progress=lambda fraction, stage: stages.append(stage))
    assert [s for s in stages if s.startswith("Loading tile")] == [f"Loading tile {k} of 4" for k in range(1, 5)]
    assert result.image_paths == [str(r.image_path) for r in records]
    images = read_display_images(result.image_paths)
    assert len(images) == 4 and images[0][0].shape == images[0][1]  # small enough: full size


def test_the_cache_is_saved_in_the_folder_or_else_in_the_user_cache(tmp_path):
    data, user = tmp_path / "data", tmp_path / "user"
    data.mkdir()
    write_contour_folder(data)
    with pytest.warns(UserWarning):
        result = analyse_folder(data, "contour CSV", Settings(), log=lambda line: None)
    assert load_cache(data, user) is None

    assert save_cache(result, user) == data / CACHE_NAME
    loaded, saved = load_cache(data, user)
    np.testing.assert_array_equal(loaded.moving.residuals, result.moving.residuals)
    np.testing.assert_array_equal(loaded.stitch.corrections, result.stitch.corrections)
    assert loaded.tile_ids == result.tile_ids and loaded.settings == result.settings and len(saved) == 16
    assert loaded.contact_sizes is None  # none measured

    (data / CACHE_NAME).unlink()
    (data / CACHE_NAME).mkdir()  # the data folder's file cannot be written
    assert save_cache(result, user) == cache_paths(data, user)[1]
    assert load_cache(data, user) is not None


def test_a_new_run_keeps_the_last_five_runs_it_replaced_as_backups(tmp_path, monkeypatch):
    data, user = tmp_path / "data", tmp_path / "user"
    data.mkdir()
    write_contour_folder(data)
    with pytest.warns(UserWarning):
        result = analyse_folder(data, "contour CSV", Settings(), log=lambda line: None)
    current, backups = data / CACHE_NAME, data / BACKUPS
    start = time.mktime((2026, 10, 16, 9, 0, 0, 0, 0, -1))  # local time, as the names
    for k in range(7):
        save_cache(replace(result, log=[f"run {k}"]), user)
        os.utime(current, (start + 60 * k, start + 60 * k))  # run k saved at 09:0k
    stamps = lambda: [p.name.removeprefix("MaskReg_analysis_") for p in sorted(backups.iterdir())]
    assert stamps() == [f"20261016-09{k:02d}00.npz" for k in range(1, 6)]  # runs 1-5; run 0, the oldest, deleted
    assert load_cache(data, user)[0].log == ["run 6"]
    with np.load(backups / "MaskReg_analysis_20261016-090500.npz") as arrays:
        assert "run 5" in str(arrays["info"])

    os.utime(current, (start + 300, start + 300))  # run 6 saved in the same second as run 5
    save_cache(replace(result, log=["run 7"]), user)
    assert stamps()[-2:] == ["20261016-090500.npz", "20261016-090501.npz"] and len(stamps()) == 5

    save_cache(replace(result, log=["run 7, sizes added"]), user, backup=False)  # the same run: no backup
    assert len(stamps()) == 5 and load_cache(data, user)[0].log == ["run 7, sizes added"]

    def disk_full(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(np, "savez_compressed", disk_full)
    with pytest.raises(OSError, match="could not be saved"):
        save_cache(replace(result, log=["run 8"]), user)
    assert load_cache(data, user)[0].log == ["run 7, sizes added"] and len(stamps()) == 5
    assert not list(tmp_path.rglob("*.part"))


def rgb_pixels(image: QtGui.QImage) -> np.ndarray:
    """(height, width, 3) int: the image's pixels."""
    image = image.convertToFormat(QtGui.QImage.Format.Format_RGB888)
    rows = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
    return rows[:, :3 * image.width()].reshape(image.height(), image.width(), 3).astype(int)


def test_a_copied_figure_looks_as_on_screen_at_twice_the_pixels():
    """Copy / Save image at 2x (D187): the lines twice as wide and the legend twice as large, as everything else,
    the bar graphs' outlines (drawings pyqtgraph keeps) too; the screen's own drawing is left as it was."""
    style.setup()
    pg.mkQApp()
    view = pg.GraphicsLayoutWidget()
    view.resize(400, 300)
    plot = view.addPlot()
    style.legend(plot)
    plot.plot([0, 10], [0, 0], pen=pg.mkPen("#ff0000", width=2), name="line")  # red, its sample in the legend
    plot.addItem(pg.BarGraphItem(x0=[6], y0=[-8], width=[3], height=[4], pen=pg.mkPen("#0000ff", width=1), brush=None))
    plot.setRange(xRange=(0, 10), yRange=(-10, 10), padding=0)
    view.show()
    settle()
    screen = rgb_pixels(view.viewport().grab().toImage())
    small, large = (rgb_pixels(style.render_image(view, scale)) for scale in (1, 2))
    red = lambda p: (p[..., 0] > 200) & (p[..., 1] < 200)
    blue = lambda p: (p[..., 2] > 200) & (p[..., 0] < 200)
    ink = lambda p, colour: ((255 - p[..., 1]) * colour(p)).sum()  # how much of a colour: a wider line has more
    assert large.shape[:2] == (2 * small.shape[0], 2 * small.shape[1])
    # The plotted line across the middle column, the bar's left side across its middle row: twice as wide.
    middle = lambda p: p[:, p.shape[1] // 2]
    assert ink(middle(large), red) == pytest.approx(2 * ink(middle(small), red), rel=0.25)
    bar_row = lambda p: p[np.flatnonzero(blue(p).any(axis=1)).mean().astype(int)]
    assert ink(bar_row(large)[: large.shape[1] * 2 // 3], blue) == pytest.approx(
        2 * ink(bar_row(small)[: small.shape[1] * 2 // 3], blue), rel=0.25)
    # The legend's sample line in the top quarter: twice as long.
    sample = lambda p: np.ptp(np.flatnonzero(red(p[: p.shape[0] // 4]).any(axis=0)))
    assert sample(large) == pytest.approx(2 * sample(small), abs=2)
    assert QtGui.QPainter.setPen.__name__ == "setPen"  # Qt's own again
    np.testing.assert_array_equal(rgb_pixels(view.viewport().grab().toImage()), screen)
    view.close()


def test_figures_are_white_and_label_mask_coordinates(tmp_path):
    style.setup()
    pg.mkQApp()
    axis = style.MaskAxis("bottom", origin_nm=12000.0)  # data in nm relative to x = 12 µm
    assert axis.tickStrings([0.0, 500.0], axis.scale, 500.0) == ["12.0", "12.5"]
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    view = RegistrationView(result, use_opengl=False)
    view.resize(1200, 900)
    view.show()
    QtWidgets.QApplication.processEvents()
    image = style.render_image(view.figure)
    assert image.width() == 2 * view.figure.viewport().width()
    assert image.pixelColor(2, 2).name() == "#ffffff"
    table = view.profiles()
    assert table[0][0] == "row y (µm)" and table[0][3] == "row mean dr (nm)" and table[0][4] == "column x (µm)"
    assert len(table) == max(len(view.row_y), len(view.column_x)) + 1

    # The profiles beside a map follow it: the row profile its y, the column profile its x.
    panel = view.maps[0][0]
    panel.map.vb.setRange(xRange=(0.2, 0.8), yRange=(1.0, 3.0), padding=0)
    panel.map.vb.sigRangeChangedManually.emit([True, True])  # as a zoom with the mouse: the other maps follow
    QtWidgets.QApplication.processEvents()
    assert np.allclose(panel.rows.vb.viewRange()[1], panel.map.vb.viewRange()[1])
    assert np.allclose(panel.columns.vb.viewRange()[0], panel.map.vb.viewRange()[0])
    rows_line = panel.rows.listDataItems()[0].getData()  # rotated: x = mean error, y = row position
    np.testing.assert_allclose(rows_line[0], view.row_mean[:, 0])
    (ax, ay), (mx, my) = view.arrow_panel.map.vb.viewRange(), panel.map.vb.viewRange()
    assert np.allclose(ay, my) and np.isclose(np.mean(ax), np.mean(mx))  # same area (x as wide as each map's shape)
    dr_line = view.arrow_panel.rows.listDataItems()[0].getData()  # beside the arrows: the mean |error| per row
    _, dr_mean, _ = row_means(view.design_nm[:, 1], np.linalg.norm(view.error_nm, axis=1), result.settings.row_gap_nm)
    np.testing.assert_allclose(dr_line[0], dr_mean)

    # Arrows: one shaft and two head strokes per contact, scaled, coloured by their length.
    assert arrow_points(view) == 6 * len(view.error_nm)
    assert sum(len(item.getData()[0]) > 0 for item in view.arrows) > 1  # several colours
    view.dr_bar.setLevels((0.0, 1e6))  # every arrow in the first colour, in contact order
    view.arrow_scale.setValue(1000)
    x, y = view.arrows[0].getData()
    np.testing.assert_allclose([x[1] - x[0], y[1] - y[0]], view.error_nm[0] * 1000 / 1000)  # nm x 1000 on the map, in µm
    stitching = StitchingView(result, use_opengl=False)
    assert not stitching.load_button.isEnabled()  # contour CSVs: no images
    view.close()


def settle():
    for _ in range(5):
        QtWidgets.QApplication.processEvents()


def assert_fitted(view):
    """Every map shows the full height of its contacts (extent) and no more, centred on them in x (D117)."""
    low, high = view.extent()
    for panel in view.panels:
        (x0, x1), (y0, y1) = panel.map.vb.viewRange()
        pixel = (y1 - y0) / panel.map.vb.height()
        assert y0 == pytest.approx(low[1], abs=pixel) and y1 == pytest.approx(high[1], abs=pixel)
        assert (x0 + x1) / 2 == pytest.approx((low[0] + high[0]) / 2, abs=pixel)


def test_view_all_fits_the_maps_to_the_height_of_their_contacts(tmp_path):
    """At start, after View All in any map and after a resize, every map shows the full height of its contacts,
    centred on them in x and as wide as the map is: a map's width does not depend on the contacts' shape. A zoom
    with the mouse is kept when the window is resized (D117)."""
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    widths = []
    for design in (result.design_nm, result.design_nm[:, ::-1]):  # 2 stripes x 3 tiles: taller than wide; and wide
        view = RegistrationView(replace(result, design_nm=design), use_opengl=False)
        view.resize(1400, 900)
        view.show()
        settle()
        assert_fitted(view)
        widths.append(view.maps[0][0].map.vb.width())
        low, high = view.extent()
        assert np.ptp(view.position_um, axis=0) == pytest.approx(high - low - view.pitch_nm / 1000)  # half a pitch around
        panel = view.maps[0][0]

        panel.map.vb.scaleBy((0.5, 0.5))  # a zoom with the mouse
        panel.map.vb.sigRangeChangedManually.emit([True, True])
        zoomed = panel.map.vb.viewRange()
        view.resize(1300, 850)
        settle()
        assert not view.fitted and np.mean(panel.map.vb.viewRange()[1]) == pytest.approx(np.mean(zoomed[1]))
        panel.map.vb.menu.viewAll.trigger()  # View All in a colour map: every map fitted again
        settle()
        assert_fitted(view)
        view.resize(1600, 1000)
        settle()
        assert_fitted(view)
        view.close()
    assert widths[0] == pytest.approx(widths[1], rel=0.1)  # not shaped like the contacts (2 : 3 and 3 : 2)


def test_each_mean_per_row_takes_a_range_of_its_own(tmp_path):
    """Boxes just below each mean per row (D119): Auto at start, fitted to its values, the boxes showing its range;
    a range typed in sets that plot alone, kept when the stripes change; a zoom with the mouse there shows its range
    in its boxes; View All there: Auto again. The boxes lie over the figure, not in its images."""
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    view = RegistrationView(result, use_opengl=False)
    view.resize(1400, 900)
    view.show()
    settle()
    plots = [panel.rows for panel in view.panels]  # dr, dx, dy
    x_range = lambda plot: list(plot.vb.viewRange()[0])
    shown = lambda boxes: [box.value() for box in boxes.boxes]
    image = style.render_image(view.figure)
    for plot, boxes in zip(plots, view.row_ranges):
        assert boxes.auto.isChecked() and shown(boxes) == pytest.approx(x_range(plot), abs=0.01)
        under = view.figure.mapFromScene(plot.sceneBoundingRect()).boundingRect()
        assert abs(boxes.y() - under.bottom()) <= 4 and under.left() < boxes.geometry().center().x() < under.right()
        area = boxes.geometry().translated(-view.figure.viewport().pos())  # in the figure's image, at 2x: blank
        area = area.intersected(QtCore.QRect(0, 0, image.width() // 2, image.height() // 2))
        assert all(image.pixelColor(2 * x, 2 * y).name() == "#ffffff"
                   for x in range(area.left(), area.right(), 4) for y in range(area.top(), area.bottom(), 4))

    before = [x_range(plot) for plot in plots]
    dx = view.row_ranges[1]
    dx.boxes[0].setValue(-3.0)
    dx.boxes[1].setValue(3.0)
    assert x_range(plots[1]) == pytest.approx([-3.0, 3.0]) and not dx.auto.isChecked()
    assert x_range(plots[0]) == pytest.approx(before[0]) and x_range(plots[2]) == pytest.approx(before[2])
    view.stripes.set_selected([1])
    assert x_range(plots[1]) == pytest.approx([-3.0, 3.0])

    dy = view.row_ranges[2]
    plots[2].vb.scaleBy((0.5, 1.0))  # a zoom with the mouse
    plots[2].vb.sigRangeChangedManually.emit([True, False])
    assert not dy.auto.isChecked() and shown(dy) == pytest.approx(x_range(plots[2]), abs=0.01)
    assert x_range(plots[1]) == pytest.approx([-3.0, 3.0])
    plots[2].vb.menu.viewAll.trigger()
    assert dy.auto.isChecked() and plots[2].vb.autoRangeEnabled()[0] and not dx.auto.isChecked()
    view.close()


def test_each_mean_per_row_gives_its_range_three_ways_and_draws_each_on_request(tmp_path):
    """One line just below each mean per row's range boxes (D127): its range (max − min) over all rows, of its largest
    ramp and between two lines dragged by hand. Each kind's tick box (off at start) draws its min and max on the graph
    as two vertical lines: for all and ramp the rows they come from circled, the ramp's rows shaded; the manual lines
    are dragged, kept when the stripes change and left out of the graph's Auto range. Each graph's ticks are its own.
    The line of ranges lies over the figure, not in its images."""
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    view = RegistrationView(result, use_opengl=False)
    view.resize(1400, 900)
    view.show()
    settle()
    image = style.render_image(view.figure)
    for lines, boxes, k in zip(view.range_lines, view.row_ranges, (2, 0, 1)):  # dr, dx, dy
        spread = np.ptp(view.row_mean[:, k])
        assert lines.boxes["all"].text() == f"all {spread:.2f}"
        assert lines.boxes["manual"].text() == f"manual {spread:.2f}"  # the manual lines start at the min and max
        assert not any(box.isChecked() for box in lines.boxes.values())
        assert not any(item.isVisible() for items in lines.items.values() for item in items)
        assert lines.y() >= boxes.geometry().bottom() and not lines.geometry().intersects(boxes.geometry())
        assert lines.geometry().right() < view.figure.width()  # centred under the graph, unless that runs past it
        assert lines.geometry().right() == view.figure.width() - 1 or \
            lines.geometry().center().x() == pytest.approx(boxes.geometry().center().x(), abs=2)
        area = lines.geometry().translated(-view.figure.viewport().pos())  # in the figure's image, at 2x: blank
        area = area.intersected(QtCore.QRect(0, 0, image.width() // 2, image.height() // 2))
        assert all(image.pixelColor(2 * x, 2 * y).name() == "#ffffff"
                   for x in range(area.left(), area.right(), 4) for y in range(area.top(), area.bottom(), 4))
    assert not any(a.geometry().intersects(b.geometry()) for a, b in zip(view.range_lines, view.range_lines[1:]))
    view.columns_box.setChecked(True)  # the means per column below: the lines of ranges stay above them
    settle()
    for panel, lines in zip(view.panels, view.range_lines):
        assert lines.geometry().bottom() < view.figure.mapFromScene(panel.columns.sceneBoundingRect()).boundingRect().top()
    view.columns_box.setChecked(False)

    dx, mean = view.range_lines[1], view.row_mean[:, 0]
    row_um = (view.row_y - view.origin[1]) / 1000
    dx.boxes["all"].setChecked(True)
    assert all(item.isVisible() for item in dx.items["all"])
    assert not any(item.isVisible() for item in view.range_lines[2].items["all"])  # dy's own tick
    assert [line.value() for line in dx.lines["all"]] == pytest.approx([mean.min(), mean.max()])
    x, y = dx.marks["all"].getData()
    assert list(x) == pytest.approx([mean.min(), mean.max()]) and list(y) == pytest.approx(
        [row_um[mean.argmin()], row_um[mean.argmax()]])

    dx.boxes["ramp"].setChecked(True)
    assert dx.shade.isVisible() and all(item.isVisible() for item in dx.items["ramp"])
    first, last = largest_ramp(mean, 8 * noise_sigma(mean))  # Auto
    assert dx.boxes["ramp"].text() == f"ramp {np.ptp(mean[first:last + 1]):.2f}"
    assert dx.shade.getRegion() == pytest.approx((row_um[first], row_um[last]))
    view.wiggle.setValue(100.0)  # no wiggle that tall: the ramp is the whole profile
    assert dx.boxes["ramp"].text() == f"ramp {np.ptp(mean):.2f}"
    assert dx.shade.getRegion() == pytest.approx((row_um[0], row_um[-1]))
    view.wiggle.setValue(0.0)

    low, high = dx.lines["manual"]
    assert low.movable and high.movable
    low.setValue(0.1)  # dragged, past the other line: the range is between them either way
    high.setValue(-0.2)
    assert dx.boxes["manual"].text() == "manual 0.30" and "min -0.20 nm, max +0.10 nm" in dx.boxes["manual"].toolTip()
    view.stripes.set_selected([1])
    assert dx.boxes["manual"].text() == "manual 0.30"
    assert dx.boxes["all"].text() == f"all {np.ptp(view.row_mean[:, 0]):.2f}"
    dx.boxes["manual"].setChecked(True)
    high.setValue(50.0)  # far outside: Auto still fits the profile alone
    settle()
    assert view.row_ranges[1].auto.isChecked() and dx.plot.vb.viewRange()[0][1] < 50
    view.close()


def result_with_failures(folder):
    """The contour test folder analysed, with failures made up for the Stitching tab to draw (the stitching itself is
    left as it was): two measured overlaps and one design overlap not matched, one tile not stitched (design)."""
    from affine_ransac.pipeline import RejectedPair
    folder.mkdir(exist_ok=True)
    write_contour_folder(folder)
    with pytest.warns(UserWarning):
        result = analyse_folder(folder, "contour CSV", Settings(), log=lambda line: None)
    for p in result.stitch.pairs[:2]:
        result.stitch.rejected.append(RejectedPair(p.i, p.j, p.box, 9, 1, True))
    p = result.design_stitch.pairs[1]
    result.design_stitch.rejected.append(RejectedPair(p.i, p.j, p.box, 9, 0, True))
    result.design_stitch.corrections[5] = np.nan
    return result


def test_overlaps_not_matched_and_tiles_not_stitched_are_layers_of_their_own(tmp_path):
    """D107: on an OpenGL viewport pyqtgraph draws plot lines in their colour and width only, so the dashed overlaps
    not matched looked like the tiles not stitched. Now filled boxes in the colour of their stitching, and thick red
    outlines, drawn by QPainter; each its own check box, off at start."""
    pg.mkQApp()
    view = StitchingView(result_with_failures(tmp_path), use_opengl=False)
    measured, design = view.layers["Overlaps not matched"]
    tiles = view.layers["Tiles not stitched"]
    assert [len(item.opts["x0"]) for item in (measured, design, tiles)] == [2, 1, 1]
    for item, color in ((measured, style.SEM), (design, style.DESIGN)):
        assert isinstance(item, pg.BarGraphItem) and item.opts["brush"].color().name() == color
        assert not item.isVisible()
    assert isinstance(tiles, pg.BarGraphItem) and tiles.opts["pen"].widthF() == 3 and not tiles.isVisible()
    view.boxes["Overlaps not matched"].setChecked(True)
    assert measured.isVisible() and design.isVisible() and not tiles.isVisible()
    view.boxes["Tiles not stitched"].setChecked(True)
    assert tiles.isVisible()
    label = view.names[0]  # D108: dark text on a white label, readable over the SEM images
    assert label.color.name() == style.TEXT and label.fill.color().alpha() > 200
    view.close()


def test_the_stitching_status_says_how_serious_it_is(tmp_path):
    """D109: "Stitching incomplete" did not say whether the results could be trusted. Now, worst first: an error
    (overlaps paired one row off), a warning (tiles not stitched: not measured), or OK, with a note when overlaps were
    not matched (every tile still stitched)."""
    pg.mkQApp()

    def status(result):
        view = StitchingView(result, use_opengl=False)
        text = view.status.text()
        view.close()
        return text
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        clean = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    text = status(clean)
    assert clean.slipped == [] and "Stitching OK.</b>" in text and "All 6 tiles stitched." in text

    result = result_with_failures(tmp_path / "failures")
    result.design_stitch.corrections[5] = 0.0  # every tile stitched: overlaps not matched only
    text = status(result)
    assert "Stitching OK, with overlaps not matched." in text and "2 measured and 1 design overlap(s)" in text
    assert "Warning" not in text and "Tick <i>Overlaps not matched</i> to see where" in text

    result.design_stitch.corrections[5] = np.nan
    text = status(result)
    assert "Warning: 1 of 6 tiles not stitched." in text and "Stitching OK" not in text
    assert "Tick <i>Overlaps not matched</i> and <i>Tiles not stitched</i>" in text

    result.slipped = [(0, 3)]
    text = status(result)
    assert text.index("Error: 1 overlap(s) paired one contact row off?") < text.index("Warning")
    assert "(CD000000 / CD000003)" in text
    result.settings = replace(result.settings, stitch_method="image by image")  # D133: checked on its own placement
    text = status(result)
    assert "Error: 1 overlap(s) do not line up." in text and "row off" not in text
    assert "another shift of one image pairs clearly more," in text
    result.settings = replace(result.settings, stitch_method="fingerprint")  # D144: checked by its residuals
    text = status(result)
    assert "Error: 1 overlap(s) do not line up." in text and "another shift of one image fits clearly better" in text
    result.settings = replace(result.settings, stitch_method="all overlaps")

    result.slipped = None  # a run saved before the check was kept
    assert "saved before MaskReg kept the check" in status(result)


def rotated_run(folder, **settings):
    """The contour test folder with the measured field rotated by 1 mrad (an affine the stitching leaves in), analysed
    with moving windows of 2 µm every 1 µm (several windows over its 8 µm)."""
    folder.mkdir(exist_ok=True)
    write_contour_folder(folder, sem_error=lambda k, local, mask: mask @ np.array([[0.0, 1e-3], [-1e-3, 0.0]]))
    with pytest.warns(UserWarning):
        return analyse_folder(folder, "contour CSV", replace(Settings(), moving_window_um=2.0, moving_step_um=1.0,
                                                             **settings), log=lambda line: None)


def test_each_tile_is_corrected_by_the_moving_window_of_its_place(tmp_path):
    """D142: a window's affine in mask nm gives each contact its registration error (design + residual); a tile as a
    whole takes the window nearest its stitched design centre, of its own stripe when fitted per stripe."""
    r = rotated_run(tmp_path)
    m = r.moving
    assert len(m.centres_nm) > 3
    corrected = np.array([apply_affine(window_affine(m, w), p[None])[0] for w, p in zip(m.window, r.sem_nm)])
    np.testing.assert_allclose(corrected, r.design_nm + m.residuals, atol=1e-6)
    y = r.centers[:, 1] + r.design_stitch.corrections[:, 1]
    nearest = [int(np.argmin(np.abs(m.centres_nm - y_k))) for y_k in y]
    np.testing.assert_array_equal(tile_affines(r), [window_affine(m, w) for w in nearest])

    per_stripe = rotated_run(tmp_path / "per stripe", moving_window_per_stripe=True)
    p = per_stripe.moving
    windows = [window_affine(p, w) for w in range(len(p.centres_nm))]
    chosen = [next(w for w, a in enumerate(windows) if np.array_equal(a, t)) for t in tile_affines(per_stripe)]
    assert [int(p.stripe[w]) for w in chosen] == per_stripe.stripe.tolist()


def test_stitched_plus_affine_shows_the_measured_side_as_the_registration_errors_do(tmp_path):
    """D142: the placement Stitched + affine moves the measured centres and SEM images by their tile's moving-window
    affine (the design stays stitched); the SEM–design pairs (off at start) join each contact's design centre to its
    measured centre, in this placement its registration error at true length, in red where longer than half the
    contact spacing (paired with a neighbouring design contact); none at the nominal placement."""
    pg.mkQApp()
    r = rotated_run(tmp_path)
    r.moving.residuals[0] += (PITCH, 0.0)  # contact 0 as if paired with its neighbour on the right
    view = StitchingView(r, use_opengl=False)
    assert [view.placement.itemText(i) for i in range(view.placement.count())] == ["Stitched", "Nominal",
                                                                                   "Stitched + affine"]
    normal, long = view.layers["SEM–design pairs"]
    assert not view.boxes["SEM–design pairs"].isChecked() and not normal.isVisible() and not long.isVisible()
    # arrows: per pair its shaft (design centre, measured centre) and two head strokes
    np.testing.assert_allclose(np.column_stack(normal.getData())[1::6] + view.origin, r.sem_nm)  # before the affine
    view.set_images([(np.zeros((8, 8), np.uint8), (8, 8)) for _ in r.centers])

    view.placement.setCurrentIndex(2)
    view.boxes["SEM–design pairs"].setChecked(True)
    assert normal.isVisible() and long.isVisible()
    points = np.column_stack(normal.getData()) + view.origin
    np.testing.assert_allclose(points[0::6], r.design_nm[1:], atol=1e-6)
    np.testing.assert_allclose(points[1::6], r.design_nm[1:] + r.moving.residuals[1:], atol=1e-6)
    np.testing.assert_allclose(np.column_stack(long.getData())[:2] + view.origin,
                               [r.design_nm[0], r.design_nm[0] + r.moving.residuals[0]], atol=1e-6)
    assert len(long.getData()[0]) == 6
    affines, shift = tile_affines(r), view.shifts["stitched"][0]
    expected = np.concatenate([apply_affine(affines[k], p + shift[k]) for k, p in enumerate(r.sem_points)])
    np.testing.assert_allclose(np.column_stack(view.layers["Measured centres"].getData()) + view.origin, expected,
                               atol=1e-6)
    design = np.concatenate([p + view.shifts["stitched"][1][k] for k, p in enumerate(r.design_points)])
    np.testing.assert_allclose(np.column_stack(view.layers["Design centres"].getData()) + view.origin, design)
    for k, item in enumerate(view.image_items):  # the image's centre where its tile's affine puts the stitched one
        centre = item.mapToParent(QtCore.QPointF(4.0, 4.0))
        np.testing.assert_allclose([centre.x(), centre.y()],
                                   apply_affine(affines[k], (r.centers[k] + shift[k])[None])[0] - view.origin, atol=1e-6)

    view.placement.setCurrentIndex(1)
    assert normal.getData()[0] is None or len(normal.getData()[0]) == 0
    centre = view.image_items[0].mapToParent(QtCore.QPointF(4.0, 4.0))
    np.testing.assert_allclose([centre.x(), centre.y()], r.centers[0] - view.origin, atol=1e-6)
    view.close()

    failed = StitchingView(replace(r, moving=None), use_opengl=False)  # a failed run has no moving window
    assert failed.placement.count() == 2
    failed.close()


def corner_folder_view(tmp_path):
    """The image test folder analysed with min_matched 2, which leaves one design corner overlap not matched (tiles 1
    and 2: each .oas file has 2 contacts in it, they share 1), in a Stitching tab laid out offscreen."""
    records = write_image_folder(tmp_path)
    with pytest.warns(UserWarning, match="design stitching: every tile stitched; 1 overlapping pair"):
        result = analyse_folder(tmp_path, "images", replace(IMAGE_SETTINGS, min_matched=2), records,
                                log=lambda line: None)
    assert [(f.i, f.j) for f in result.design_stitch.rejected if f.failed] == [(1, 2)]
    view = StitchingView(result, use_opengl=False)
    view.resize(1200, 800)
    view.show()
    pg.mkQApp().processEvents()
    return result, view


def click(view, x_nm, y_nm):
    """A left click on the plot at mask (x, y) nm, as the scene delivers it."""
    from types import SimpleNamespace
    scene = view.plot.vb.mapViewToScene(QtCore.QPointF(x_nm - view.origin[0], y_nm - view.origin[1]))
    view._clicked(SimpleNamespace(button=lambda: QtCore.Qt.MouseButton.LeftButton, double=lambda: False,
                                  scenePos=lambda: scene))


def test_a_click_on_a_tile_shows_which_image_it_is(tmp_path):
    """D112: a click shows the tile there alone (outline and name), its SEM image in front of the others, and beside
    the plot what is wrong with it in words; a click beside every tile clears it. A click on a legend entry unticks its
    layer."""
    pg.mkQApp()
    result, view = corner_folder_view(tmp_path)
    view.set_images(read_display_images(result.image_paths))
    assert view.selection is None and view.details.isHidden()

    click(view, 0.0, -700.0)  # tile 1 only
    assert view.selection == ("tile", 1) and not view.details.isHidden()
    boxes = [item for item in view.selection_items if isinstance(item, pg.BarGraphItem)]
    labels = [item.toPlainText() for item in view.selection_items if isinstance(item, pg.TextItem)]
    assert len(boxes) == 2 and all(len(b.opts["x0"]) == 1 for b in boxes) and labels == ["T1"]  # its outline only
    assert [item.zValue() for item in view.image_items] == [-10, -9, -10, -10]  # its image in front
    text = view.details.toPlainText()
    assert text.startswith("T1\nstripe 1, centre (0.000, -0.600) µm")
    assert "Not matched, so not used to stitch" in text and "T2 (upper right), design: show why" in text
    assert "Used: T0 (above), T3 (right)" in text
    click(view, 330.0, -100.0)  # in tiles 0 and 2: tile 2's centre is the nearer
    assert view.selection == ("tile", 2) and [item.zValue() for item in view.image_items] == [-10, -10, -9, -10]
    click(view, -200.0, 200.0)  # tile 0: its corner with tile 3 has too few contacts, which is not a fault
    text = view.details.toPlainText()
    assert "Nothing wrong: every overlap with enough contacts was matched." in text
    assert "Used: T1 (below), T2 (right)" in text and "Skipped, too few contacts (fewer than min_matched): T3" in text

    (x0, x1), (y0, y1) = view.plot.vb.viewRange()  # inside the plot, at its left edge: beside every tile
    beside = np.array([x0 + 0.01 * (x1 - x0), (y0 + y1) / 2]) + view.origin
    assert not np.any(np.all(np.abs(result.centers - beside) <= result.sizes / 2, axis=1))
    click(view, *beside)
    assert view.selection is None and view.details.isHidden() and view.selection_items == []
    assert all(item.zValue() == -10 for item in view.image_items)

    sample, label = view.plot.legend.items[0]
    assert label.text.startswith("Tile outlines")
    from types import SimpleNamespace
    sample.mouseClickEvent(SimpleNamespace(button=lambda: QtCore.Qt.MouseButton.LeftButton, accept=lambda: None))
    pg.mkQApp().processEvents()
    assert not view.boxes["Tile outlines"].isChecked() and not view.layers["Tile outlines"].isVisible()
    view.close()


def test_a_box_not_matched_shows_why(tmp_path):
    """D112: with Overlaps not matched shown, a click in its box (or "show why" beside a tile) shows only its two tiles
    and each one's contacts in it, filled for the first and hollow for the second, named in the legend, and explains
    the verdict in words: here each file has 2 contacts in the corner but they share 1, and 2 pairs are needed."""
    pg.mkQApp()
    result, view = corner_folder_view(tmp_path)
    assert "(all at corners, where two images share only a few contacts)" in view.status.text()
    click(view, 300.0, -300.0)  # the corner box, while the layer is off: a tile
    assert view.selection[0] == "tile"
    view.boxes["Overlaps not matched"].setChecked(True)
    click(view, 300.0, -300.0)
    assert view.selection == ("overlap", 1, 2)

    marks = {name: np.column_stack(item.getData()) + view.origin for item, name in view.selection_legend}
    assert sorted(marks) == ["T1: design contacts in the overlap", "T2: design contacts in the overlap"]
    np.testing.assert_allclose(sorted(marks["T1: design contacts in the overlap"].tolist()),
                               [[270.0, -360.0], [270.0, -270.0]], atol=1e-6)  # T1's file only has the first
    np.testing.assert_allclose(sorted(marks["T2: design contacts in the overlap"].tolist()),
                               [[270.0, -270.0], [360.0, -270.0]], atol=1e-6)  # T2's file only has the second
    legend = [label.text for _, label in view.plot.legend.items]
    assert "T1: design contacts in the overlap" in legend and "T2: design contacts in the overlap" in legend
    text = view.details.toPlainText()
    assert text.startswith("Overlap T1 – T2") and "a corner overlap" in text
    assert "Design: not matched. 1 pair(s) found, 2 needed (min_matched)" in text
    assert "T1 has 2 contact(s) in the overlap (■), T2 has 2 (□)" in text and "Measured: skipped" in text

    view._link(QtCore.QUrl("tile:2"))  # the links beside the plot
    assert view.selection == ("tile", 2) and view.selection_legend == []
    view.boxes["Overlaps not matched"].setChecked(False)
    view._link(QtCore.QUrl("overlap:2:1"))  # "show why": the overlap, shown whole even with the layer off
    assert view.selection == ("overlap", 2, 1)
    (x0, x1), (y0, y1) = view.plot.vb.viewRange()
    corner = np.array([300.0, -300.0]) - view.origin
    assert x0 < corner[0] < x1 and y0 < corner[1] < y1 and y1 - y0 < 1000.0
    view.close()


def test_an_overlap_left_out_of_the_stitching_image_by_image_says_how_many_of_its_contacts_paired(tmp_path):
    """D139: stitched image by image, an overlap is used only if half the contacts both images should see pair up where
    the placement put them; the explanation of one left out says so, with the gate it paired them within."""
    from affine_ransac.release.views import overlap_details
    result = result_with_failures(tmp_path)
    result.settings = replace(result.settings, stitch_method="image by image")
    rejected = result.stitch.rejected[-1]

    text = overlap_details(result, rejected.i, rejected.j)

    assert "Where the placement image by image put the two images, 1 of the 9 contacts both should see pair up" in text
    assert "(a quarter of the contact spacing)" in text and "nm (max_match_nm)" not in text


def test_the_contours_are_found_again_as_the_run_found_them(tmp_path):
    """D113: read_contours detects and refines every image again with the run's settings: the same contacts per tile,
    and the centres the run used (refined) are exactly the run's. An image changed since the run is named with !!."""
    records = write_image_folder(tmp_path)
    result = analyse_folder(tmp_path, "images", IMAGE_SETTINGS, records, log=lambda line: None)
    lines = []
    c = read_contours(result, log=lines.append)

    assert lines == [] and np.bincount(c.tile).tolist() == [len(p) for p in result.sem_points]
    for k in range(4):
        np.testing.assert_array_equal(c.refined_centres[c.tile == k] + result.centers[k], result.sem_points[k])
    shift = np.linalg.norm(c.refined_centres - c.detected_centres, axis=1)
    assert 0 < np.median(shift) < 1.0  # the two methods differ, a little on these clean images
    first = c.detected[c.start[0]:c.start[1]]
    assert np.array_equal(first[0], first[-2]) and np.isnan(first[-1]).all()  # closed, then a NaN row
    assert c.start[-1] == len(c.detected) == len(c.refined) and int(np.isnan(c.detected[:, 0]).sum()) == len(c.tile)

    cv2.imencode(".jpg", np.full((512, 512), 110, np.uint8))[1].tofile(str(records[2].image_path))  # blank now
    lines = []
    read_contours(result, log=lines.append)
    assert lines == ["!! The contours of 1 tile(s) do not give the centres of the run (an image changed since the "
                     "run?): ['T2']"]


def test_the_contour_settings_reach_every_tile_of_the_run_and_load_contours(tmp_path):
    """D128: contour settings changed in the parameters (e.g. by the contour diagnosis) are used for every tile, those
    loaded in worker processes too, and by Load contours, which then gives the run's centres again."""
    records = write_image_folder(tmp_path)
    plain = analyse_folder(tmp_path, "images", IMAGE_SETTINGS, records, log=lambda line: None)
    changed = analyse_folder(tmp_path, "images", replace(IMAGE_SETTINGS, edge_blur_px=2.0, normal_span=5), records,
                             log=lambda line: None)

    assert not any(np.array_equal(a, b) for a, b in zip(plain.sem_points, changed.sem_points))
    lines = []
    read_contours(changed, log=lines.append)
    assert lines == []


def test_detected_and_refined_contours_and_centres_are_layers(tmp_path, monkeypatch):
    """D113: once loaded, four layers like the others (ticked then): the contours and centres from the detection and
    after refinement, at the placement shown. Contours are drawn for the contacts in view only, none if more than
    MAX_CONTOURS are, with a note to zoom in."""
    from affine_ransac.release import views
    pg.mkQApp()
    records = write_image_folder(tmp_path)
    result = analyse_folder(tmp_path, "images", IMAGE_SETTINGS, records, log=lambda line: None)
    view = StitchingView(result, use_opengl=False, on_load_contours=lambda: None)
    view.resize(1200, 800)
    view.show()
    assert view.contours_button.isEnabled()
    assert not any(view.boxes[name].isEnabled() for name in views.CONTOURS) and "Detected contours" not in view.layers

    view.set_contours(read_contours(result))
    assert all(view.boxes[name].isEnabled() and view.boxes[name].isChecked() for name in views.CONTOURS)
    assert not view.contours_button.isEnabled()
    legend = [label.text for _, label in view.plot.legend.items]
    assert legend[-4:] == ["Detected contours (otsu)", "Refined contours (mid-level)", "Detected centres (otsu)",
                           "Refined centres (mid-level)"]
    assert "Measured (SEM) centres, refined" in legend
    x, _ = view.layers["Detected contours"].getData()
    assert int(np.isnan(x).sum()) == len(view.contours.tile)  # all 225 contacts in view: each contour drawn
    refined = np.column_stack(view.layers["Refined centres"].getData())
    np.testing.assert_allclose(refined + view.origin,
                               np.concatenate(result.sem_points) + view.shifts["stitched"][0][view.contours.tile])

    view.placement.setCurrentIndex(2)  # D142: stitched + affine, each tile's centres by its moving-window affine
    affines = tile_affines(result)
    np.testing.assert_allclose(
        np.column_stack(view.layers["Refined centres"].getData()) + view.origin,
        np.concatenate([apply_affine(affines[k], p + view.shifts["stitched"][0][k])
                        for k, p in enumerate(result.sem_points)]), atol=1e-6)
    view.placement.setCurrentIndex(1)  # nominal: the centres are the run's, as measured
    np.testing.assert_allclose(np.column_stack(view.layers["Refined centres"].getData()) + view.origin,
                               np.concatenate(result.sem_points))
    monkeypatch.setattr(views, "MAX_CONTOURS", 100)
    view.update_contours()
    x, _ = view.layers["Detected contours"].getData()
    assert x is None or len(x) == 0  # pyqtgraph gives None for no data
    assert view.contours_note.text() == "Zoom in to see the contours"
    view.plot.vb.setRange(xRange=(-100.0, 100.0), yRange=(-100.0, 100.0), padding=0)  # a few contacts
    view.update_contours()
    x, _ = view.layers["Refined contours"].getData()
    assert 0 < int(np.isnan(x).sum()) <= 100 and view.contours_note.text() == ""
    view.boxes["Refined contours"].setChecked(False)
    assert not view.layers["Refined contours"].isVisible() and view.layers["Detected contours"].isVisible()
    view.close()

    # D124: a run with refinement none measured with the detected contours, so the refined layers are not offered
    plain = StitchingView(replace(result, settings=replace(result.settings, refinement="none")), use_opengl=False,
                          on_load_contours=lambda: None)
    plain.set_contours(view.contours)
    assert all(plain.boxes[name].isEnabled() and plain.boxes[name].isChecked()
               for name in ("Detected contours", "Detected centres"))
    assert not any(plain.boxes[name].isEnabled() or plain.boxes[name].isChecked()
                   for name in ("Refined contours", "Refined centres"))
    assert "Measured (SEM) centres, detected" in [label.text for _, label in plain.plot.legend.items]
    plain.close()


def test_contours_are_loaded_on_request_and_kept(tmp_path, monkeypatch):
    records = write_image_folder(tmp_path)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    window = make_window(tmp_path)
    window.preferences.setValue("settings", '{"layer": 1, "datatype": 0, "detection": "otsu"}')
    window.open_folder(str(tmp_path))
    wait(window)
    assert window.stitching_view.contours_button.isEnabled()
    window.load_contours()
    wait(window)
    assert window.contours is not None and window.stitching_view.boxes["Refined contours"].isChecked()
    window.set_gpu(False)  # drawn again: the contours loaded are kept
    assert window.stitching_view.contours is window.contours
    assert not window.stitching_view.contours_button.isEnabled()


def test_the_overlaps_paired_one_row_off_are_saved_with_the_run(tmp_path):
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    result.slipped = [(0, 3), (1, 4)]
    save_cache(result, tmp_path / "user")
    assert load_cache(tmp_path, tmp_path / "user")[0].slipped == [(0, 3), (1, 4)]
    result.slipped = None  # a run saved before D109: not known
    save_cache(result, tmp_path / "user", backup=False)
    assert load_cache(tmp_path, tmp_path / "user")[0].slipped is None


def arrow_points(view) -> int:
    """The points of all arrows drawn, over every colour."""
    return sum(len(item.getData()[0]) for item in view.arrows)


def make_window(tmp_path):
    style.setup()
    pg.mkQApp()
    preferences = QtCore.QSettings(str(tmp_path / "preferences.ini"), QtCore.QSettings.Format.IniFormat)
    preferences.setValue("use_opengl", "false")
    return MaskRegWindow(preferences, cache_dir=str(tmp_path / "user cache"))


def test_parameters_remembered_with_the_old_check_box_read_as_a_refinement(tmp_path):
    """D124: STITCH_REFINED is gone from the parameters; unticked, as remembered, it reads as refinement none."""
    import json
    assert "stitch_refined" not in PARAMETERS["images"] and "refinement" in PARAMETERS["images"]
    window = make_window(tmp_path)
    window.preferences.setValue("settings", json.dumps({"stitch_refined": False, "refinement": "mid-level"}))
    assert window.settings().refinement == "none"
    window.preferences.setValue("settings", json.dumps({"stitch_refined": True}))
    assert window.settings().refinement == DEFAULTS.refinement == "mid-level"
    window.close()


def test_realignment_is_a_parameter_of_image_folders():
    assert "realign" in PARAMETERS["images"]
    assert "realign" not in PARAMETERS["contour CSV"]


def test_a_run_with_lines_is_refused(tmp_path):
    """D153: lines are only found in the contour diagnosis window; the pattern is a parameter of image folders, so
    that it can be set to contours (which runs, D156) or back to contacts."""
    assert "pattern" in PARAMETERS["images"] and "pattern" not in PARAMETERS["contour CSV"]
    assert DEFAULTS.pattern == "contacts"
    with pytest.raises(ValueError, match="Lines can only be tried in the contour diagnosis window"):
        analyse_folder(tmp_path, "images", replace(DEFAULTS, pattern="lines"), records=[])


LINE_PITCH, LINE_PIXEL, LINE_SIZE = 80.0, 2.0, 200  # nm, nm, px: images of 400 nm


def write_line_folder(folder, errors):
    """Images one above the other (overlapping by a quarter) of bright vertical lines LINE_PITCH apart, each really
    lying `errors[k]` nm from its stage position; their records, without .oas files."""
    import cv2
    from types import SimpleNamespace
    fov, records = LINE_SIZE * LINE_PIXEL, []
    for k, error in enumerate(np.asarray(errors, dtype=float)):
        nominal = np.array([0.0, k * 0.75 * fov])
        fine = (np.arange(LINE_SIZE * 8) + 0.5) / 8 - 0.5  # 8 samples per pixel, averaged: edges at sub-pixel places
        x = (fine - (LINE_SIZE - 1) / 2) * LINE_PIXEL + nominal[0] + error[0]
        row = 60.0 + 120.0 * (np.mod(x, LINE_PITCH) < LINE_PITCH / 2).reshape(LINE_SIZE, 8).mean(axis=1)
        image = np.tile(row, (LINE_SIZE, 1)) + np.random.default_rng(k).normal(0, 4, (LINE_SIZE, LINE_SIZE))
        image = cv2.GaussianBlur(image, (0, 0), 1.0).clip(0, 255).astype(np.uint8)
        cv2.imencode(".png", image)[1].tofile(str(folder / f"{k}.png"))
        records.append(SimpleNamespace(tile_id=f"T{k}", image_path=folder / f"{k}.png", oas_path=None,
                                       center_x_nm=nominal[0], center_y_nm=nominal[1], fov_x_nm=fov, fov_y_nm=fov))
    return records


def test_a_run_with_contours_stitches_the_images_by_their_contours_and_stops_there(tmp_path):
    """D156: pattern contours places the images by their contours: across the lines from the edges, along them from
    the stage. The run ends as an AnalysisFailed marked stitched_only, whose result the Stitching tab shows, with
    the images' contours on request; nothing is compared with the design yet."""
    from affine_ransac.release.analysis import AnalysisFailed
    from affine_ransac.release.views import tile_details
    pg.mkQApp()
    errors = np.array([[0.0, 0.0], [6.4, -3.0], [-4.6, 5.0]])
    records = write_line_folder(tmp_path, errors)
    s = replace(DEFAULTS, pattern="contours", dark_contacts=False, max_match_nm=20.0)

    def stitched(s):  # (what the run stopped with, its log, its progress)
        lines, stages = [], []
        with pytest.raises(AnalysisFailed, match="stitched by their contours") as stopped:
            analyse_folder(tmp_path, "images", s, records, log=lines.append,
                           progress=lambda fraction, stage: stages.append(stage))
        return stopped, lines, stages

    stopped, lines, stages = stitched(s)
    assert "Contours of image 3 of 3" in stages and "Stitching overlap 2 of 2 by its contours" in stages
    result = stopped.value.result
    assert stopped.value.stitched_only and result.moving is None
    moved = result.stitch.corrections - result.stitch.corrections[0]
    np.testing.assert_allclose(moved[:, 0], errors[:, 0], atol=0.3)  # across the lines: from the edges
    assert np.ptp(result.stitch.corrections[:, 1]) == 0              # along them: the stage position
    text = "\n".join(lines)
    assert re.search(r"Stitching by contours: 3 of 3 images placed in \S+ s, all at once \(search 20 nm", text)
    assert "0 placed both ways by their edges; 3 across straight edges only" in text
    assert "Overlaps after the stitching: 2 with edges in both images" in text
    assert [line for line in lines if "!!" in line] == ["!! Not compared with the design: no image has an .oas clip"]
    assert "Contour stitching time: list the places where each overlap fits:" in text
    assert "Contour stitching time: solve all positions together:" in text
    assert "Contour stitching time: check overlaps after placement:" in text
    assert "Contour stitching time: the steps done at the same time add up" in text
    assert re.search(r"^Stitching by contours computes on \d+ CPU threads?$", text, re.MULTILINE)  # no GPU asked for
    assert "Contour stitching work: images=3, overlaps=2" in text and "places=" in text
    assert "Contour stitching slowest step:" in text
    one_by_one, lines, stages = stitched(replace(s, contour_stitching=ONE_BY_ONE))  # the way back (D220)
    assert "Placing image 3 of 3 by its contours" in stages
    np.testing.assert_allclose(np.diff(one_by_one.value.result.stitch.corrections, axis=0),
                               np.diff(result.stitch.corrections, axis=0), atol=0.05)
    before = "\n".join(lines)
    assert re.search(r"3 of 3 images placed in \S+ s, one image after the other \(", before) and "exact_shifts=" in before
    assert "Contour stitching time: compare candidate shifts exactly:" in before
    assert "Contour extraction:" in text and "denoise=none, upscale=1" in text
    assert "Contour extraction work: interior level of every region (group pixels and select medians):" in text
    assert "summed across workers (not run elapsed time)" in text

    view = StitchingView(result, use_opengl=False, on_load_contours=lambda: None, not_measured={})
    assert "Stitching by contours" in view.status_text() and "Overlaps after" in view.status_text()
    assert "Shift from the stitching by contours" in tile_details(result, 1)
    view.set_contours(read_contours(result))
    assert not view.contours.tile.size == 0 and view.boxes["Refined contours"].isChecked()
    assert not view.boxes["Refined centres"].isEnabled()  # only contacts have a centre
    x, y = view.layers["Refined contours"].getData()  # at the placement shown first: stitched
    assert np.isfinite(x).sum() > 1000
    # the edges of all three images lie on each other across the lines: every edge is half a pitch from the next
    edges_x = x[np.isfinite(x)] + view.origin[0]
    half = LINE_PITCH / 2
    common = np.angle(np.exp(2j * np.pi * edges_x / half).mean()) * half / (2 * np.pi)  # where the edges lie, mod half
    assert np.median(np.abs(np.mod(edges_x - common + half / 2, half) - half / 2)) < 0.3


def wait(window, seconds=120):
    end = time.time() + seconds
    while window.busy and time.time() < end:
        pg.mkQApp().processEvents()
        time.sleep(0.01)
    assert not window.busy, "the job did not finish"


def test_opening_a_folder_analyses_it_once_then_opens_the_saved_result(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    write_contour_folder(data)
    window = make_window(tmp_path)
    assert not window.actions["restart"].isEnabled()

    window.open_folder(str(data))
    assert window.busy and window.status.bar.isVisible() is not None
    wait(window)
    assert (data / CACHE_NAME).is_file() and "No saved analysis" in window.log_view.toPlainText()
    tabs = window.centralWidget()
    assert [tabs.tabText(k) for k in range(tabs.count())] == ["Stitching", "Registration"]
    assert "contacts" in window.status.idle.text() and window.actions["restart"].isEnabled()

    analysed = window.result
    window.open_folder(str(data))
    wait(window)
    assert "Saved analysis of" in window.log_view.toPlainText() and window.result is not analysed

    # Parameters changed: the restart uses them and saves over the old result, which is kept as a backup.
    window.preferences.setValue("settings", '{"moving_window_um": 3.0, "moving_step_um": 1.0}')
    window.restart()
    wait(window)
    assert window.result.settings.moving_window_um == 3.0
    reopened, _ = load_cache(data, tmp_path / "user cache")
    assert reopened.settings.moving_window_um == 3.0
    assert len(list((data / BACKUPS).iterdir())) == 1 and "Previous run kept as" in window.log_view.toPlainText()


def test_folders_shown_are_listed_in_open_recent_newest_first(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    write_contour_folder(data)
    window = make_window(tmp_path)
    for k in range(12):
        (tmp_path / f"old{k}").mkdir()
        window.remember_folder(str(tmp_path / f"old{k}"))
    (tmp_path / "old11").rmdir()  # gone from the disk

    window.open_folder(data.as_posix())  # forward slashes, as the folder dialog gives them
    wait(window)
    recent = window.recent_folders()
    assert len(recent) == release_app.RECENT and recent[0] == str(data) and recent[1] == str(tmp_path / "old11")
    window.remember_folder(str(tmp_path / "old10"))
    window.remember_folder(str(data))  # the same folder moves up, once
    assert window.recent_folders()[:2] == [str(data), str(tmp_path / "old10")]

    window.fill_recent_menu()
    actions = [a for a in window.recent_menu.actions() if not a.isSeparator()]
    assert len(actions) == release_app.RECENT + 1 and actions[-1].text() == "Clear list"
    gone = next(a for a in actions if "old11" in a.text())
    assert "not found" in gone.text() and not gone.isEnabled()
    opened = []
    monkeypatch.setattr(window, "open_folder", opened.append)
    actions[1].trigger()
    assert opened == [str(tmp_path / "old10")] and window.preferences.value("last_folder") == opened[0]
    actions[-1].trigger()
    assert window.recent_folders() == []


def test_sem_images_are_loaded_on_request(tmp_path, monkeypatch):
    records = write_image_folder(tmp_path)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    window = make_window(tmp_path)
    window.preferences.setValue("settings", '{"layer": 1, "datatype": 0, "detection": "otsu"}')
    window.open_folder(str(tmp_path))
    wait(window)
    view = window.stitching_view
    assert view.load_button.isEnabled() and not view.images_box.isEnabled()
    window.load_images()
    wait(window)
    assert len(view.image_items) == 4 and view.images_box.isChecked() and not view.load_button.isEnabled()
    view.opacity.setValue(40)
    assert view.image_items[0].opacity() == 0.4 and view.opacity_label.text() == "40 %"
    window.gpu_action.setChecked(False)
    window.set_gpu(False)  # rebuilt: the images loaded are kept
    assert len(window.stitching_view.image_items) == 4


def test_the_design_pattern_is_loaded_on_request_in_stripe_colours(tmp_path, monkeypatch):
    records = write_image_folder(tmp_path)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    window = make_window(tmp_path)
    window.preferences.setValue("settings", '{"layer": 1, "datatype": 0, "detection": "otsu"}')
    window.open_folder(str(tmp_path))
    wait(window)
    view = window.stitching_view
    assert view.design_button.isEnabled() and not view.design_box.isEnabled()
    window.load_design()
    wait(window)
    r = window.result
    assert [k for k, _ in view.design_items] == [0, 1, 2, 3] and view.design_box.isChecked()
    assert all(mask.max() == 1 and mask.mean() > 0.05 for mask in window.design)  # the contacts are filled
    for k, item in view.design_items:  # each at its file's position, in its stripe's colour
        rect = item.mapRectToParent(item.boundingRect())
        np.testing.assert_allclose([rect.center().x(), rect.center().y()],
                                   r.oas_centers[k] - view.origin + view.shifts["stitched"][1][k], atol=1)
        color = QtGui.QColor(style.STRIPES[int(r.stripe[k]) % len(style.STRIPES)])
        assert tuple(item.lut[1][:3]) == (color.red(), color.green(), color.blue())
    reopened, _ = load_cache(tmp_path, str(tmp_path / "user cache"))
    assert reopened.oas_paths == r.oas_paths and np.allclose(reopened.oas_centers, r.oas_centers)


def test_tone_reversed_design_files_show_their_contacts_not_a_block(tmp_path):
    """D106: a tone-reversed .oas draws the area around the holes as one shape; filling it showed a solid block.
    Load design now shows the holes, the contacts the analysis read."""
    from test_pipeline import LATTICE, NOMINAL, visible, write_design
    records = write_image_folder(tmp_path)
    normal = [str(r.oas_path) for r in records]
    for k, r in enumerate(records):  # the same contacts, drawn as the frame minus the holes
        r.oas_path = tmp_path / f"{k}_reversed.oas"
        write_design(r.oas_path, visible(LATTICE - NOMINAL[k], margin=0), reversed=True)
    result = analyse_folder(tmp_path, "images", IMAGE_SETTINGS, records, log=lambda line: None)
    assert len(result.design_nm) > 150  # the analysis reads them tone reversed

    masks = read_design_images(result)
    for drawn, expected in zip(masks, read_design_images(replace(result, oas_paths=normal))):
        assert 0.1 < drawn.mean() < 0.3  # contacts, not a block (it was 1.0)
        np.testing.assert_array_equal(drawn, expected)


def write_layers(path, layers, empty=()):
    """An .oas with one box on each (layer, datatype) of `layers`, and the layers `empty` defined without shapes."""
    import klayout.db as kdb
    layout = kdb.Layout()
    top = layout.create_cell("TOP")
    for layer, datatype in layers:
        top.shapes(layout.layer(layer, datatype)).insert(kdb.Box(0, 0, 40, 40))
    for layer, datatype in empty:
        layout.layer(layer, datatype)
    layout.write(str(path))


def test_the_contact_layer_is_detected_in_the_oas_files(tmp_path):
    from types import SimpleNamespace
    from affine_ransac.analysis import detect_layer
    def records(*paths):
        return [SimpleNamespace(oas_path=p) for p in paths] + [SimpleNamespace(oas_path=None)]
    write_layers(tmp_path / "a.oas", [(7, 0)], empty=[(1, 0)])  # an empty layer does not count
    write_layers(tmp_path / "b.oas", [(7, 0)])
    assert detect_layer(records(tmp_path / "a.oas", tmp_path / "b.oas")) == (7, 0)

    write_layers(tmp_path / "c.oas", [(7, 0), (8, 1)])
    with pytest.raises(ValueError, match=r"2 layers.*7/0 \(e.g. a.oas\), 8/1 \(e.g. c.oas\)"):
        detect_layer(records(tmp_path / "a.oas", tmp_path / "c.oas"))
    write_layers(tmp_path / "d.oas", [], empty=[(1, 0)])
    with pytest.raises(ValueError, match="No .oas file holds any shape"):
        detect_layer(records(tmp_path / "d.oas"))


def test_an_image_run_uses_the_detected_layer_whatever_the_settings_say(tmp_path):
    records = write_image_folder(tmp_path)  # contacts on layer 1/0
    lines = []
    result = analyse_folder(tmp_path, "images", Settings(layer=100, datatype=5, detection="otsu"), records,
                            log=lines.append)
    assert (result.settings.layer, result.settings.datatype) == (1, 0)
    assert lines[0].startswith("Contact layer 1/0")


def test_release_defaults(tmp_path):
    window = make_window(tmp_path)
    assert window.settings().max_match_nm == 100.0
    assert "layer" not in PARAMETERS["images"] and "datatype" not in PARAMETERS["images"]  # detected


def test_the_scan_comes_from_the_file_numbers():
    """D79, D192: the file numbers give the stripes as measured and which way each ran, logged as found; a
    forward-only raster is a scan like any other. Without distinct numbers: the stripes by centre x, with !!."""
    from affine_ransac.pipeline import measurement_pairs, tile_stripes
    from affine_ransac.release.analysis import file_numbers, measured_scan
    sizes = np.full((6, 2), 2880.0)
    # 2 stripes x 3 images, serpentine: stripe 1 measured downward (CD1 at the top), stripe 2 upward.
    centers = np.array([(0, 2), (0, 1), (0, 0), (1, 0), (1, 1), (1, 2)], dtype=float) * 2600
    names = [f"CD{k:06d}" for k in range(1, 7)]
    lines = []
    scan = measured_scan(names, centers, sizes, tile_stripes(centers), Settings(), lines.append)
    assert scan.first_upward is False and scan.stripe.tolist() == [0, 0, 0, 1, 1, 1]
    assert lines == ["Scan (file numbers): 2 stripes along y, serpentine, the first downward"]

    lines = []  # every stripe upward: a raster, not a serpentine, and no !!
    raster = np.array([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], dtype=float) * 2600
    scan = measured_scan(names, raster, sizes, tile_stripes(raster), Settings(first_stripe_upward=False), lines.append)
    assert scan.first_upward is True and lines == ["Scan (file numbers): 2 stripes along y, each measured upward"]
    lines = []  # rows along x, each from the left: the stripes are the rows
    rows = raster[:, ::-1] * [1, -1]
    scan = measured_scan(names, rows, sizes, tile_stripes(rows), Settings(first_stripe_upward=False), lines.append)
    assert lines == ["Scan (file numbers): 2 stripes along x, each measured left to right"]
    assert scan.first_upward is False and scan.direction.tolist() == [[1.0, 0.0], [1.0, 0.0]]  # kept: not along y

    lines = []  # horizontal L/S (D170): as before D192, the stripes by centre x, the pairs from the detected direction
    scan = measured_scan(names, raster, sizes, tile_stripes(raster), Settings(first_stripe_upward=False), lines.append,
                         by_x_only=True)
    assert lines[:2] == ["2 stripe(s)", "Scan: first stripe measured upward (file numbers)"]
    assert lines[2].startswith("!! Stripe(s) [2] do not alternate")
    assert scan.first_upward is True and scan.pairs == measurement_pairs(raster, tile_stripes(raster), True)

    assert file_numbers(["CD7", "CD10"]).tolist() == [7, 10]
    assert file_numbers(["CD7", "tile"]) is None and file_numbers(["A1", "B1"]) is None
    lines = []
    scan = measured_scan(["a", "b", "c", "d", "e", "f"], rows, sizes, tile_stripes(rows), Settings(), lines.append)
    assert scan.first_upward is True and scan.stripe.tolist() == tile_stripes(rows).tolist()  # fallback
    assert scan.pairs == measurement_pairs(rows, tile_stripes(rows), True)
    assert lines[0].startswith("!! The file names carry no distinct numbers") and "3 stripe(s) taken by centre x" in lines[0]


def test_a_run_stores_the_detected_direction(tmp_path):
    write_contour_folder(tmp_path)  # CD000000..: each stripe from its bottom up
    lines = []
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(first_stripe_upward=False), log=lines.append)
    assert result.settings.first_stripe_upward is True
    assert "Scan (file numbers): 2 stripes along y, each measured upward" in lines
    assert "first_stripe_upward" not in PARAMETERS["images"] + PARAMETERS["contour CSV"]


SCAN_STEP = 2600.0  # the scan folders' image step (D192), nm; FOV and PITCH those of the contour test folder
SHORT = Settings(moving_window_um=3.0, moving_step_um=1.0)  # several windows over the synthetic fields


def write_scan_folder(folder, steps, sem_error=None, seed=0) -> np.ndarray:
    """One contour CSV per image of a scan, named CD000000... in measurement order, at the positions `steps` (in image
    steps): the contacts of a PITCH lattice inside each field, each image off by a stage error of its own (seeded) and
    0.1 nm noise; sem_error(k, local_nm, mask_nm) as write_contour_folder's. Returns the image centres, nm."""
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)
    centres = np.array(steps, dtype=float) * SCAN_STEP
    low, high = centres.min(axis=0) - FOV, centres.max(axis=0) + FOV
    lattice = np.array([(x, y) for x in np.arange(low[0], high[0], PITCH) for y in np.arange(low[1], high[1], PITCH)])
    for k, centre in enumerate(centres):
        contacts = lattice[np.all(np.abs(lattice - centre) < FOV / 2 - 30, axis=1)]
        sem = contacts - rng.normal(0, 2.0, 2) + rng.normal(0, 0.1, contacts.shape)
        if sem_error is not None:
            sem += sem_error(k, contacts - centre, contacts)
        rows = [",".join(f"{float(v)!r}" for v in (*(d - centre), *d, *m)) for d, m in zip(contacts, sem)]
        (folder / f"CD{k:06d}.csv").write_text("\n".join(["DesignX,DesignY,DesignX_Add,DesignY_Add,SEMX_Add,SEMY_Add"]
                                                         + rows) + "\n", encoding="utf-8")
    return centres


def analysed_scan(folder, steps, settings=SHORT, sem_error=None, lines=None):
    write_scan_folder(folder, steps, sem_error)
    return analyse_folder(folder, "contour CSV", settings, log=(lambda line: None) if lines is None else lines.append)


def row_steps(rows=3, columns=6):
    """Rows along x, the next row lower, each measured from the left (the user's raster, D192)."""
    return [(x, -y) for y in range(rows) for x in range(columns)]


def bow_along_x(k, local, mask):
    """A slow change along x, as stage drift during a row: up to 5 nm in x, 2.5 nm in y."""
    bow = 5.0 * ((mask[:, 0] - 6500.0) / 6500.0) ** 2
    return np.column_stack([bow, -0.5 * bow])


@pytest.mark.parametrize("first_upward", [True, False])
def test_a_vertical_serpentine_keeps_its_stripes_and_its_moving_window_residuals(tmp_path, monkeypatch, first_upward):
    """D192: a vertical serpentine measured from its left stripe gets the stripes of tile_stripes and, its stripes
    side by side being one group along y, exactly the residuals of the old computation (moving_window_affine on the
    merged contacts along y); per stripe (D123) exactly those of moving_window_per_stripe along y."""
    from affine_ransac.fitting import moving_window
    from affine_ransac.pipeline import tile_stripes
    from test_pipeline import serpentine_steps
    steps = serpentine_steps(3, 4, first_upward)
    lines = []
    result = analysed_scan(tmp_path / "serpentine", steps, sem_error=bow_along_x, lines=lines)
    centres = np.array(steps, dtype=float) * SCAN_STEP
    np.testing.assert_array_equal(result.stripe, tile_stripes(centres))
    assert result.stripe_direction.tolist() == [[0.0, 1.0]] * 3 and result.group.tolist() == [0] * 12
    assert f"Scan (file numbers): 3 stripes along y, serpentine, the first {'up' if first_upward else 'down'}ward" in lines
    old = moving_window.moving_window_affine(result.sem_nm, result.design_nm, 3000.0, 1000.0)
    assert len(old.centres_nm) > 3
    np.testing.assert_array_equal(result.moving.residuals, old.residuals)
    np.testing.assert_array_equal(result.moving.centres_nm, old.centres_nm)
    assert result.moving.direction.tolist() == [[0.0, 1.0]] * len(old.centres_nm)

    calls = []
    original = moving_window.moving_window_per_stripe

    def both(sem, design, stripe, members, window, step, **options):  # the new call and the old one, same inputs
        calls.append((original(sem, design, stripe, members, window, step, **options),
                      original(sem, design, stripe, members, window, step)))
        return calls[-1][0]
    monkeypatch.setattr("affine_ransac.release.analysis.moving_window_per_stripe", both)
    per_stripe = analysed_scan(tmp_path / "per stripe", steps, replace(SHORT, moving_window_per_stripe=True),
                               bow_along_x)
    (new, before), = calls
    np.testing.assert_array_equal(per_stripe.moving.residuals, before.residuals)
    np.testing.assert_array_equal(new.centres_nm, before.centres_nm)


def test_rows_measured_forward_only_get_their_rows_as_stripes_and_windows_along_x(tmp_path):
    """The user's raster (D192): rows along x, the next row lower, x back to its start. The rows are the stripes, the
    log says so without !!, and the windows slide along x: they follow a change along the rows, which windows along y
    (each over the whole width) cannot. Only the images within a row are measured one after the other, so the stitching
    in measurement order places one row (known, docs/OPEN.md) and says so."""
    lines = []
    with pytest.warns(UserWarning, match=r"SEM, measurement order stitching incomplete: 12 tile\(s\)"):
        result = analysed_scan(tmp_path, row_steps(), sem_error=bow_along_x, lines=lines)
    assert result.stripe.tolist() == np.repeat([0, 1, 2], 6).tolist() and result.group.tolist() == [0] * 18
    assert result.stripe_direction.tolist() == [[1.0, 0.0]] * 3
    assert "Scan (file numbers): 3 stripes along x, each measured left to right" in lines
    assert not [line for line in lines if line.startswith("!!")]
    m = result.moving
    assert len(m.centres_nm) > 5 and m.direction.tolist() == [[1.0, 0.0]] * len(m.centres_nm)
    assert np.abs(m.residuals).max() < 1.0  # the 5 nm bow along x followed
    along_y = moving_window_affine_of(result)
    assert np.abs(along_y.residuals).max() > 2.0

    # Stitched + affine (D142): each tile by the window nearest its centre along x
    design_shift = placement_corrections(result.stitch.corrections, result.design_stitch.corrections)["mean"][1]
    x = result.centers[:, 0] + design_shift[:, 0]
    nearest = [int(np.argmin(np.abs(m.centres_nm - x_k))) for x_k in x]
    np.testing.assert_array_equal(tile_affines(result), [window_affine(m, w) for w in nearest])


def moving_window_affine_of(result):
    """The windows along y over the merged contacts, as every run before D192."""
    from affine_ransac.fitting.moving_window import moving_window_affine
    return moving_window_affine(result.sem_nm, result.design_nm, 3000.0, 1000.0)


def test_a_cell_frame_gets_the_windows_of_each_edge_along_it(tmp_path):
    """D192: the edges of a cell frame are groups of their own, each fitted on its images' observations along its
    own direction; every tile takes the windows of its own group (Stitched + affine too)."""
    from test_pipeline import frame_steps
    edges, _ = frame_steps(last=4)
    lines = []
    result = analysed_scan(tmp_path, edges, sem_error=lambda k, local, mask: 2e-4 * mask, lines=lines)
    assert "Scan (file numbers): 4 stripes, 2 along x and 2 along y" in lines
    assert result.group.tolist() == np.repeat([0, 1, 2, 3], [5, 4, 4, 3]).tolist()
    m = result.moving
    assert m.stripe.size == 0 and set(m.group.tolist()) == {0, 1, 2, 3}
    np.testing.assert_array_equal(m.direction, result.stripe_direction[m.group])
    assert any(line.startswith(f"Moving-window affine per group of stripes side by side: {len(m.centres_nm)} "
                               f"windows in 4 groups") for line in lines)
    assert np.abs(m.residuals).max() < 1.0  # a scale of 2e-4 (up to 2 nm) removed in every edge
    windows = [window_affine(m, w) for w in range(len(m.centres_nm))]
    chosen = [next(w for w, a in enumerate(windows) if np.array_equal(a, t)) for t in tile_affines(result)]
    assert [int(m.group[w]) for w in chosen] == result.group.tolist()
    pg.mkQApp()
    view = RegistrationView(result, use_opengl=False)
    assert "fitted per group of stripes side by side, every image by its own group's windows" in view.summary.text()
    assert "window 3 µm, step 1 µm, along x and y" in view.summary.text()
    view.close()


ONE_ROW_IN_ORDER = pytest.mark.filterwarnings("ignore:SEM, measurement order stitching incomplete:UserWarning")


@ONE_ROW_IN_ORDER
def test_a_window_of_fewer_than_3_contacts_is_skipped_and_said(tmp_path):
    """D192: in MaskReg a window of fewer than 3 contacts no longer stops the run: it is skipped with one !! line, its
    contacts corrected by the nearest window fitted. (Windows of 50 nm along x between the columns of contacts.)"""
    lines = []
    result = analysed_scan(tmp_path, row_steps(2, 3), replace(SHORT, moving_window_um=0.05, moving_step_um=0.05),
                           lines=lines)
    skipped = [line for line in lines if "moving window(s) of fewer than 3 contacts skipped" in line]
    assert len(skipped) == 1 and skipped[0] == (f"!! {len(result.moving.skipped)} moving window(s) of fewer than 3 "
                                                f"contacts skipped: their contacts are corrected by the nearest window")
    assert len(result.moving.skipped) > 10 and np.isfinite(result.moving.residuals).all()


def test_a_stripe_without_a_window_of_3_contacts_is_said_and_left_uncorrected():
    """D192, per stripe: a stripe whose windows all hold fewer than 3 contacts gets no correction (NaN), counted in
    the !! line, which names the stripe."""
    from types import SimpleNamespace
    from affine_ransac.release.analysis import fitted_moving_window
    design = np.array([(x, y) for x in np.arange(0, 5000, 200.0) for y in np.arange(0, 5000, 200.0)])
    design = np.vstack([design, [[9000.0, 0.0], [9000.0, 4800.0]]])  # tile 1, stripe 1: two contacts of its own
    sem = design + np.random.default_rng(8).normal(0, 0.1, design.shape)
    observations = SimpleNamespace(sem_nm=sem, design_nm=design, tile=np.r_[np.zeros(len(design) - 2, int), 1, 1])
    contacts = SimpleNamespace(sem_nm=sem, design_nm=design, members=[np.array([k]) for k in range(len(design))])
    lines = []
    moving = fitted_moving_window(observations, contacts, np.array([0, 1]), np.array([[0.0, 1.0], [0.0, 1.0]]),
                                  np.array([0, 1]), np.array([[0.0, 1.0], [0.0, 1.0]]),
                                  replace(SHORT, moving_window_per_stripe=True), lines.append)
    assert np.isnan(moving.residuals[-2:]).all() and np.isfinite(moving.residuals[:-2]).all()
    assert lines[-1] == (f"!! {len(moving.skipped)} moving window(s) of fewer than 3 contacts skipped in stripe(s) 2: "
                         f"their contacts are corrected by the nearest window of their own stripe; 2 contact(s) with no "
                         f"such window are not corrected (no error, not shown)")


@ONE_ROW_IN_ORDER
def test_the_tabs_the_exports_and_the_run_file_take_contacts_without_a_correction(tmp_path):
    """D192: a contact of a stripe without a window of 3 contacts has no error (NaN): the Registration tab leaves it
    out and says how many, a stripe of such contacts alone shows every stripe; Map data leaves its dx, dy blank;
    Stitched + affine, the run file and the review take it."""
    from affine_ransac.release.agent import review
    style.setup()
    pg.mkQApp()
    result = analysed_scan(tmp_path, row_steps(), sem_error=bow_along_x)
    alone = contact_stripes_of(result)[:, 2]  # the last row's contacts, as if it had no window of 3 contacts
    result.moving.residuals[alone] = np.nan
    view = RegistrationView(result, use_opengl=False)
    assert len(view.error_nm) == (~alone).sum() and np.isfinite(view.error_nm).all()
    assert f"{alone.sum()} contacts of these stripes are not corrected" in view.summary.text()
    view.stripes.set_selected([2])
    assert view.stripes.selected() == [0, 1, 2] and "No contact of the ticked stripes is corrected" in view.summary.text()
    view.copy_map_data(",")
    _, *rows = csv.reader(QtWidgets.QApplication.clipboard().text().splitlines())
    assert all(row[2:] == ["", ""] for row, blank in zip(rows, alone) if blank)
    assert all("" not in row for row, blank in zip(rows, alone) if not blank)
    view.close()

    stitching = StitchingView(result, use_opengl=False)
    stitching.placement.setCurrentIndex(2)  # Stitched + affine
    stitching.boxes["SEM–design pairs"].setChecked(True)
    assert len(stitching.layers["SEM–design pairs"][0].getData()[0]) == 6 * (~alone).sum()
    stitching.close()
    save_cache(result, tmp_path / "user")
    loaded, _ = load_cache(tmp_path, tmp_path / "user")
    np.testing.assert_array_equal(np.isnan(loaded.moving.residuals[:, 1]), alone)
    found = review(loaded)
    assert found["registration_error_after_moving_window_nm"]["count"] == (~alone).sum()
    assert np.isfinite(list(found["registration_error_after_moving_window_nm"].values())).all()


def contact_stripes_of(result):
    from affine_ransac.pipeline import contact_stripes
    return contact_stripes(result.design_nm, result.centers, result.sizes, result.stripe)


@ONE_ROW_IN_ORDER
def test_the_tabs_of_a_rows_raster_follow_its_rows(tmp_path):
    """D192, offscreen, on rows of 4 images (the inner ones with 8 neighbours): the Stripes chooser names each row by
    its y range, a ticked row shows only its contacts, the status names the windows' direction, Stitched + affine
    moves every image by its tile's window; the tile details and the spectrum's image step follow the rows. A run
    saved before D192 (no directions, no groups) still shows, its stripes named by their x range."""
    from affine_ransac.pipeline import stripe_boxes
    from affine_ransac.release.views import image_step, tile_details
    style.setup()
    pg.mkQApp()
    result = analysed_scan(tmp_path, row_steps(3, 4))
    view = RegistrationView(result, use_opengl=False)
    view.resize(1400, 900)
    view.show()
    settle()
    labels = [view.stripes.list.item(k).text() for k in range(view.stripes.list.count())]
    assert len(labels) == 3 and all(label.startswith(f"Stripe {k + 1}  (y ") for k, label in enumerate(labels))
    low, high = stripe_boxes(result.centers, result.sizes, result.stripe)  # the rows' boxes: their y ranges
    assert labels[0] == f"Stripe 1  (y {low[0, 1] / 1000:.1f} to {high[0, 1] / 1000:.1f} µm)"
    assert high[0, 1] - low[0, 1] < FOV < high[0, 0] - low[0, 0]
    assert "window 3 µm, step 1 µm, along x, fitted on every contact" in view.summary.text()
    view.stripes.set_selected([1])
    in_row = contact_stripes_of(result)[:, 1]
    np.testing.assert_array_equal(view.design_nm, result.design_nm[in_row])
    assert np.ptp(view.design_nm[:, 1]) < FOV and np.ptp(view.design_nm[:, 0]) > 3 * SCAN_STEP
    view.close()

    stitching = StitchingView(result, use_opengl=False)
    stitching.placement.setCurrentIndex(2)
    affines, shift = tile_affines(result), stitching.shifts["stitched"][0]
    expected = np.concatenate([apply_affine(affines[k], p + shift[k]) for k, p in enumerate(result.sem_points)])
    np.testing.assert_allclose(np.column_stack(stitching.layers["Measured centres"].getData()) + stitching.origin,
                               expected, atol=1e-6)
    stitching.close()
    assert "stripe 2," in tile_details(result, 5)  # the second row
    assert image_step(result, 0) == pytest.approx(SCAN_STEP, abs=30)  # within the rows
    assert image_step(result, 1) == pytest.approx(SCAN_STEP, abs=30)  # between the rows

    old = replace(result, stripe_direction=np.zeros((0, 2)), group=np.zeros(0, dtype=np.int64), analysis=10,
                  moving=replace(result.moving, direction=np.zeros((0, 2))))
    view = RegistrationView(old, use_opengl=False)
    assert view.stripes.list.item(0).text().startswith("Stripe 1  (x ") and ", along" not in view.summary.text()
    view.close()
    stitching = StitchingView(old, use_opengl=False)
    stitching.placement.setCurrentIndex(2)
    stitching.close()


def test_grid_means_average_the_points_of_each_cell():
    from affine_ransac.registration import grid_means
    points = np.array([[0.0, 0.0], [5.0, 2.0], [12.0, 1.0], [1.0, 25.0]])
    values = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0], [7.0, 40.0]])
    corner, mean, count = grid_means(points, values, 10.0)
    assert corner.tolist() == [0.0, 0.0] and mean.shape == (3, 2, 2)
    assert count.tolist() == [[2, 1], [0, 0], [1, 0]]
    np.testing.assert_allclose(mean[0, 0], [2.0, 15.0])
    np.testing.assert_allclose(mean[0, 1], [5.0, 30.0])
    assert np.isnan(mean[1, 0]).all()


def test_band_means_average_the_points_of_each_row_or_column_of_cells():
    from affine_ransac.registration import band_means, grid_means
    points = np.array([[0.0, 0.0], [5.0, 2.0], [12.0, 1.0], [1.0, 25.0]])
    values = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0], [7.0, 40.0]])
    centre, mean, count = band_means(points[:, 1], values, 10.0)
    np.testing.assert_allclose(centre, [5.0, 25.0])  # the band from 10 to 20 holds no point: left out
    np.testing.assert_allclose(mean, [[3.0, 20.0], [7.0, 40.0]])
    _, _, per_cell = grid_means(points, values, 10.0)
    assert count.tolist() == [n for n in per_cell.sum(axis=1) if n]  # the grid's rows of cells
    centre, mean, count = band_means(points[:, 0], values, 10.0)  # its columns
    np.testing.assert_allclose(centre, [5.0, 15.0])
    np.testing.assert_allclose(mean, [[11 / 3, 70 / 3], [5.0, 30.0]])
    assert count.tolist() == per_cell.sum(axis=0).tolist() == [3, 1]


def test_in_grid_average_the_profiles_average_each_row_and_column_of_cells(tmp_path):
    """Grid average: every mean per row (column) is the mean of the contacts of a row (column) of cells, at its
    centre, following the cell size; every contact: the rows and columns of contacts, as before (D125). The profiles
    table gives what is shown."""
    from affine_ransac.registration import band_means
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    view = RegistrationView(result, use_opengl=False)
    design, error = result.design_nm, result.moving.residuals
    values = np.column_stack([error, np.linalg.norm(error, axis=1)])  # dx, dy, dr
    lines = view.map_profiles + view.arrow_profiles  # dx, dy, dr: (mean per row, mean per column)

    view.cell.setValue(0.5)
    view.values.setCurrentIndex(1)  # grid average
    row_y, row_mean, _ = band_means(design[:, 1], values, 500.0)
    column_x, column_mean, _ = band_means(design[:, 0], values, 500.0)
    for k, (row_line, column_line) in enumerate(lines):
        mean, y_um = row_line.getData()
        np.testing.assert_allclose(mean, row_mean[:, k])
        np.testing.assert_allclose(y_um, (row_y - view.origin[1]) / 1000)
        np.testing.assert_allclose(column_line.getData()[1], column_mean[:, k])
    rows = view.grid_mean.shape[0]  # each point at the middle of a row of the map's cells
    middles = view.grid_corner_um[1] + (np.arange(rows) + 0.5) * 0.5
    assert np.abs(lines[0][0].getData()[1][:, None] - middles).min(axis=1).max() < 1e-9
    table = view.profiles()
    assert table[0][0] == "grid row y (µm)" and table[0][4] == "grid column x (µm)"
    assert len(table) == 1 + max(len(row_y), len(column_x))
    view.cell.setValue(1.0)
    assert len(lines[0][0].getData()[0]) == len(band_means(design[:, 1], values, 1000.0)[0])

    view.values.setCurrentIndex(0)  # every contact
    contact_y, contact_mean, _ = row_means(design[:, 1], values, result.settings.row_gap_nm)
    assert len(contact_y) > len(row_y)
    np.testing.assert_allclose(lines[1][0].getData()[0], contact_mean[:, 1])
    assert view.profiles()[0][0] == "row y (µm)"
    view.close()


def test_mean_per_row_over_at_least_leaves_out_the_points_of_too_few_contacts(tmp_path, monkeypatch):
    """D219: a contact alone on its row, 30 nm off, is a point of every mean per row at start (1 contact); with 2 its
    point is left out of them, of their range lines, of the frequency analysis and of Copy profiles, and the box says
    how many rows lost a point; the maps and the means per column keep it. A row whose dx and dr come from one contact,
    its dy from all of them (D217: the others measured along y only), keeps its dy point. In grid average the contacts
    of a row of cells count. Back to 1: as at start."""
    from types import SimpleNamespace
    from affine_ransac.registration import band_means, group_rows
    from affine_ransac.release import views
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    design, m = result.design_nm.copy(), result.moving
    residuals = m.residuals.copy()
    lone = int(np.argmax(design[:, 0]))
    design[lone, 1] += PITCH / 2  # between two rows: a row of its own
    residuals[lone] = 30.0
    thin = np.flatnonzero(group_rows(design[:, 1], result.settings.row_gap_nm) == 0)  # the lowest row
    along_y = thin[1:]  # measured along y only: dy alone
    across, across_nm = np.full((len(design), 2), np.nan), np.full(len(design), np.nan)
    across[along_y], across_nm[along_y] = (0.0, 1.0), residuals[along_y, 1]
    residuals[along_y, 0] = np.nan
    run = replace(result, design_nm=design, across=across,
                  moving=replace(m, residuals=residuals, across_nm=across_nm))
    view = RegistrationView(run, use_opengl=False)
    opened = []  # what the frequency analysis is given
    monkeypatch.setattr(views, "SpectrumWindow", lambda *args: SimpleNamespace(show=lambda: opened.append(args)))
    lines = [view.map_profiles[0][0], view.map_profiles[1][0], view.arrow_profiles[0][0]]  # dx, dy, dr per row
    lone_y, thin_y = design[lone, 1], design[thin, 1].mean()

    def um(y_nm):
        return (y_nm - view.origin[1]) / 1000

    assert view.min_contacts.text() == "1 contact" and view.left_out.text() == ""
    before = [line.getData() for line in lines]
    columns = [view.map_profiles[k][1].getData() for k in (0, 1)]
    for _, y in before:
        assert np.isclose(y, um(lone_y)).any() and np.isclose(y, um(thin_y)).any()

    view.min_contacts.setValue(2)
    assert view.min_contacts.text() == "2 contacts"
    assert view.left_out.text() == f"2 of {len(before[1][1])} rows left out"
    for k, (line, (mean, y)) in enumerate(zip(lines, before)):
        kept = ~np.isclose(y, um(lone_y)) & ~(np.isclose(y, um(thin_y)) & (k != 1))  # dy keeps the thin row
        np.testing.assert_array_equal(line.getData()[0], mean[kept])
        np.testing.assert_array_equal(line.getData()[1], y[kept])
    assert len(view.range_lines[1].mean) == len(lines[0].getData()[0])  # dx's ranges: of the points shown
    for k in (0, 1):
        np.testing.assert_array_equal(view.map_profiles[k][1].getData()[1], columns[k][1])
    assert len(view.error_nm) == len(design)  # the maps keep every contact
    table = view.profiles()
    assert f"{lone_y / 1000:.4f}" not in [row[0] for row in table]
    thin_row, = [row for row in table if row[0] == f"{thin_y / 1000:.4f}"]
    assert thin_row[1] == "" and thin_row[2] != "" and thin_row[3] == ""  # dx, dy, dr
    view.open_spectrum(view.maps[1][0], "rows")  # dy
    _, _, subtitle, _, position, *_ = opened[-1]
    assert subtitle.endswith("every contact, rows over at least 2 contacts")
    assert not np.isclose(position, lone_y).any() and np.isclose(position, thin_y).any()

    view.cell.setValue(0.5)
    view.values.setCurrentIndex(1)  # grid average: the contacts of each row of cells
    count = band_means(design[:, 1], np.zeros((len(design), 1)), 500.0)[2]
    view.min_contacts.setValue(int(count.min()) + 1)
    assert len(lines[1].getData()[0]) == (count > count.min()).sum()

    view.values.setCurrentIndex(0)
    view.min_contacts.setValue(1)
    for line, (mean, y) in zip(lines, before):
        np.testing.assert_array_equal(line.getData()[0], mean)
        np.testing.assert_array_equal(line.getData()[1], y)
    assert view.left_out.text() == ""
    view.close()


def test_grid_average_grid_lines_and_one_graph_images(tmp_path):
    from affine_ransac.registration import grid_means
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    view = RegistrationView(result, use_opengl=False)
    view.resize(1400, 900)
    view.show()
    QtWidgets.QApplication.processEvents()

    view.cell.setValue(0.5)
    view.values.setCurrentIndex(1)  # grid average
    _, mean, count = grid_means(result.design_nm, result.moving.residuals, 500.0)
    assert view.maps[0][1].image.shape[:2] == mean.shape[:2]  # one image pixel per cell
    assert arrow_points(view) == 6 * (count > 0).sum()  # one arrow per cell with contacts
    view.values.setCurrentIndex(0)
    assert arrow_points(view) == 6 * len(result.design_nm)
    assert not view.cell.isEnabled()

    assert view.grid_lines.isChecked()  # on at start, on every map
    assert all(panel.map.getAxis("bottom").grid for panel in view.panels)
    view.grid_lines.setChecked(False)
    assert not view.arrow_panel.map.getAxis("bottom").grid

    figure, graphs = view.shown_graphs()
    names = [name for name, _ in graphs]
    assert figure is view.figure and names[1:7] == ["arrow map", "dr mean per row", "dx map", "dx mean per row",
                                                    "dy map", "dy mean per row"]  # no mean per column: hidden
    # First (after Whole figure): the graphs of dx and dy as laid out, their colour bar, nothing of dr (D116).
    assert names[0] == "dx and dy: maps, profiles, colour bar"
    (area,) = dict(graphs)[names[0]]
    on_screen = lambda item: figure.mapFromScene(item.sceneBoundingRect()).boundingRect()
    image = style.render_graph(figure, [area])
    assert (image.width(), image.height()) == (2 * on_screen(area).width(), 2 * on_screen(area).height())
    assert all(on_screen(area).contains(on_screen(plot)) for plot in area.items)
    assert on_screen(area).contains(on_screen(view.color_bar))
    assert not any(on_screen(area).intersects(on_screen(item)) for item in
                   (view.arrow_panel.map, view.arrow_panel.rows, view.dr_bar))
    assert dict(graphs)["arrow map"][-1] is view.dr_bar
    map_items = dict(graphs)["dx map"]
    assert map_items[-1] is view.color_bar  # a map comes with its colour bar
    image = style.render_graph(figure, map_items)
    on_screen = sum(figure.mapFromScene(item.sceneBoundingRect()).boundingRect().width() for item in map_items)
    assert image.width() == 2 * on_screen
    menu = [a.text() for a in view.maps[0][0].rows.vb.menu.actions()]
    assert "Copy this graph" in menu and "Save this graph..." in menu
    view.close()


def test_every_graph_has_a_copy_button_over_its_corner(tmp_path):
    """A Copy button over the top-left corner of every map and profile (D120), shown while its graph is: a map's
    copies it with its colour bar, a profile's the profile alone. Over the figure, not in its images."""
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    view = RegistrationView(result, use_opengl=False)
    view.resize(1400, 900)
    view.show()
    settle()
    buttons = {button.plot: button for button in view.copy_buttons}
    graphs = [(plot, items) for panel in view.panels for plot, items, _ in view.graphs_of(panel)]
    assert len(buttons) == len(graphs) == 9
    image = style.render_image(view.figure)
    for plot, items in graphs:
        button = buttons[plot]
        assert button.isVisible() == plot.isVisible() == (plot not in [panel.columns for panel in view.panels])
        if not plot.isVisible():
            continue
        corner = view.figure.mapFromScene(plot.sceneBoundingRect()).boundingRect().topLeft()
        assert (button.geometry().topLeft() - corner).manhattanLength() <= 6  # over its top-left corner
        area = button.geometry().translated(-view.figure.viewport().pos())
        assert all(image.pixelColor(2 * x, 2 * y).name() == "#ffffff"  # not in the figure's image
                   for x in range(area.left(), area.right(), 3) for y in range(area.top(), area.bottom(), 3))
        button.click()
        copied = QtWidgets.QApplication.clipboard().image()
        assert copied.size() == style.render_graph(view.figure, items).size()
    assert buttons[view.maps[0][0].map].toolTip().startswith("Copy the dx map")
    assert view.graphs_of(view.maps[0][0])[0][1] == [view.maps[0][0].map, view.color_bar]  # with its colour bar

    view.columns_box.setChecked(True)
    settle()
    assert all(buttons[panel.columns].isVisible() for panel in view.panels)
    view.close()


def test_symbol_size_and_line_width(tmp_path):
    """Symbol size: Auto (a disk of 0.8 x the pitch) or every contact that many pixels across at every zoom, off in
    grid average; line width: the lines of every profile (D121)."""
    from affine_ransac.view_registration import rasterize
    one = rasterize(np.array([[5.5, 5.5]]), np.array([1.0]), (0, 0, 11, 11), (11, 11), 1.5)
    assert np.isfinite(one).sum() == 9  # a radius of 1.5 px: 3 x 3 pixels (a symbol 4 px across)
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    view = RegistrationView(result, use_opengl=False)
    view.resize(1400, 900)
    view.show()
    settle()
    assert view.symbol_size.value() == 0 and view.symbol_size.text() == "Auto"
    vb = view.maps[0][0].map.vb
    centre = view.position_um.mean(axis=0)
    vb.setRange(xRange=(centre[0] - 0.5, centre[0] + 0.5), yRange=(centre[1] - 0.5, centre[1] + 0.5), padding=0)
    covered = []
    for size in (0, 3, 9):  # Auto, then 3 and 9 px
        view.symbol_size.setValue(size)
        view.draw_maps()
        covered.append(np.mean(~(view.maps[0][1].image[..., :3] == 255).all(axis=-1)))
    assert covered[1] < covered[2] < covered[0]  # zoomed in: 3 px dots < 9 px dots < disks of 0.8 x the pitch
    view.values.setCurrentIndex(1)
    assert not view.symbol_size.isEnabled()

    view.line_width.setValue(5)
    assert [line.opts["pen"].width() for lines in view.map_profiles + view.arrow_profiles for line in lines] == [5] * 6
    view.close()


def test_the_means_per_column_are_hidden_unless_ticked(tmp_path):
    """Hidden at start: out of the layout, so that the maps take their height, and out of the image menus. Ticked:
    below their maps again, aligned with them (D118)."""
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    view = RegistrationView(result, use_opengl=False)
    view.resize(1400, 900)
    view.show()
    settle()
    panel = view.maps[0][0]
    names = lambda: [name for name, _ in view.shown_graphs()[1]]
    assert not view.columns_box.isChecked() and not panel.columns.isVisible()
    assert not any("per column" in name for name in names())
    tall = panel.map.vb.height()

    view.columns_box.setChecked(True)
    settle()
    assert panel.columns.isVisible() and "dx mean per column" in names()
    assert panel.map.vb.height() < 0.9 * tall  # room for the means per column
    on_screen = lambda plot: view.figure.mapFromScene(plot.vb.sceneBoundingRect()).boundingRect()
    assert abs(on_screen(panel.columns).left() - on_screen(panel.map).left()) <= 1
    assert panel.columns.vb.viewRange()[0] == pytest.approx(panel.map.vb.viewRange()[0])  # the map's x

    view.columns_box.setChecked(False)
    settle()
    assert panel.map.vb.height() == pytest.approx(tall)
    view.close()


def test_contacts_belong_to_the_stripes_whose_box_holds_them():
    from affine_ransac.pipeline import contact_stripes
    centers = np.array([[0.0, 0.0], [0.0, 100.0], [90.0, 0.0], [90.0, 100.0]])  # two stripes, 10 nm overlap
    sizes = np.full((4, 2), 100.0)
    x = np.array([-40.0, 42.0, 45.0, 100.0, 200.0])  # stripe 0, overlap, overlap, stripe 1, outside (nearest: 1)
    xy = np.column_stack([x, np.full(5, 50.0)])
    assert contact_stripes(xy, centers, sizes, np.array([0, 0, 1, 1])).tolist() == [[True, False], [True, True],
                                                                                    [True, True], [False, True],
                                                                                    [False, True]]
    # D192: rows along x, the same tiles: a contact belongs to the row whose box (y) holds it
    xy = np.array([[45.0, -40.0], [45.0, 50.0], [45.0, 140.0], [45.0, 400.0]])  # row 0, both edges, row 1, beyond 1
    assert contact_stripes(xy, centers, sizes, np.array([0, 1, 0, 1])).tolist() == [[True, False], [True, True],
                                                                                   [False, True], [False, True]]


def test_the_registration_tab_shows_the_stripes_ticked(tmp_path):
    from affine_ransac.pipeline import contact_stripes
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    view = RegistrationView(result, use_opengl=False)
    stripes = contact_stripes(result.design_nm, result.centers, result.sizes, result.stripe)
    assert stripes.shape[1] == 2 and result.stripe.tolist() == [0, 0, 0, 1, 1, 1] and view.stripes.text() == "Stripes: all 2"
    assert len(view.error_nm) == len(result.design_nm)

    view.stripes.set_selected([1])
    assert view.stripes.text() == "Stripes: 1 of 2"
    np.testing.assert_array_equal(view.design_nm, result.design_nm[stripes[:, 1]])
    np.testing.assert_array_equal(view.error_nm, result.moving.residuals[stripes[:, 1]])  # not fitted again
    assert arrow_points(view) == 6 * stripes[:, 1].sum()

    view.stripes.list.item(1).setCheckState(QtCore.Qt.CheckState.Unchecked)  # the last one stays ticked
    assert view.stripes.selected() == [1]
    view.stripes.set_selected(range(2))
    assert len(view.error_nm) == len(result.design_nm)
    view.close()


def test_registration_map_data_copies_and_exports_every_point(tmp_path, monkeypatch):
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    view = RegistrationView(result, use_opengl=False)
    view.stripes.set_selected([1])
    view.values.setCurrentIndex(1)  # grid average
    view.arrow_panel.map.vb.setRange(xRange=(0, 0.1), yRange=(0, 0.1), padding=0)
    expected = np.column_stack([result.design_nm / 1000, result.moving.residuals])
    assert np.any(view.origin != 0) and len(view.design_nm) < len(expected)

    def save(dialog):
        assert dialog.acceptMode() == QtWidgets.QFileDialog.AcceptMode.AcceptSave
        suffix = dialog.defaultSuffix()
        assert dialog.nameFilters() == [f"{suffix.upper()} (*.{suffix})"]
        dialog.selectFile(str(tmp_path / "registration"))  # a filename entered without an extension
        return True

    monkeypatch.setattr(QtWidgets.QFileDialog, "exec", save)
    menu, = (button.menu() for button in view.findChildren(QtWidgets.QPushButton) if button.text() == "Map data")
    actions = {action.text(): action for action in menu.actions()}
    for suffix, delimiter in (("csv", ","), ("tsv", "\t")):
        actions[f"Copy {suffix.upper()}"].trigger()
        copied = QtWidgets.QApplication.clipboard().text()
        header, *rows = csv.reader(copied.splitlines(), delimiter=delimiter)
        assert header == ["x", "y", "dx", "dy"]
        np.testing.assert_array_equal(np.asarray(rows, dtype=float), expected)
        actions[f"Export {suffix.upper()}..."].trigger()
        assert (tmp_path / f"registration.{suffix}").read_text(encoding="utf-8") == copied

    def fail_write(out, _delimiter):
        out.write("partial")
        raise OSError("disk full")

    csv_path = tmp_path / "registration.csv"
    previous = csv_path.read_bytes()
    warnings = []
    monkeypatch.setattr(view, "write_map_data", fail_write)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda parent, title, message: warnings.append(message))
    actions["Export CSV..."].trigger()
    assert warnings and "disk full" in warnings[0]
    assert csv_path.read_bytes() == previous
    view.close()

    # Horizontal L/S has a vertical residual only. Its drawing uses zero dx for the arrows.
    residuals = result.moving.residuals.copy()
    residuals[:, 0] = np.nan
    result = replace(result, kind="images", settings=replace(result.settings, pattern=HORIZONTAL_LS),
                     moving=replace(result.moving, residuals=residuals))
    view = RegistrationView(result, use_opengl=False)
    view.copy_map_data("\t")
    _, *rows = csv.reader(QtWidgets.QApplication.clipboard().text().splitlines(), delimiter="\t")
    assert all(row[2] == "" for row in rows)
    np.testing.assert_array_equal(np.asarray(rows)[:, [0, 1, 3]].astype(float), expected[:, [0, 1, 3]])
    view.close()


def test_contact_sizes_are_measured_on_the_tiles_kept_and_saved_with_the_result(tmp_path):
    records = write_image_folder(tmp_path)
    result = analyse_folder(tmp_path, "images", IMAGE_SETTINGS, records, log=lambda line: None)
    assert result.tiles is None  # not kept unless asked
    with pytest.raises(ValueError, match="Contact size tab on"):
        measure_contact_sizes(result)

    result = analyse_folder(tmp_path, "images", IMAGE_SETTINGS, records, log=lambda line: None, keep_tiles=True)
    steps = []
    sizes = measure_contact_sizes(result, 0.0, lambda done, total: steps.append((done, total)))

    # One row per contact: SEM discs of 40 nm, design squares of 40 nm (as in the research app's test).
    assert steps == [(k, 4) for k in range(1, 5)]
    assert sizes.sem.shape == sizes.design.shape == (len(result.design_nm), 3)
    np.testing.assert_allclose(sizes.design, np.tile([1600.0, 40.0, 40.0], (len(sizes.design), 1)))
    np.testing.assert_allclose(np.median(sizes.sem, axis=0), [np.pi * 20 ** 2, 40, 40], rtol=0.1)

    save_cache(replace(result, contact_sizes=sizes), tmp_path / "user")
    loaded, _ = load_cache(tmp_path, tmp_path / "user")
    np.testing.assert_array_equal(loaded.contact_sizes.sem, sizes.sem)
    np.testing.assert_array_equal(loaded.contact_sizes.design, sizes.design)
    assert loaded.contact_sizes.roi_width_nm == 0.0 and loaded.tiles is None  # the tiles are never saved


def test_the_contact_size_maps_show_any_of_area_xcd_ycd_side_by_side(tmp_path):
    style.setup()
    pg.mkQApp()
    design = np.array([(x, y) for x in np.arange(0, 20_000, 100.0) for y in np.arange(0, 10_000, 100.0)])
    design_sizes = np.tile([1600.0, 40.0, 40.0], (len(design), 1))
    sem_sizes = design_sizes + [100.0, 2.0, -1.0]
    sem_sizes[:, 1] += design[:, 0] * 1e-4  # xCD grows along x, so its mean per column does
    sem_sizes[0, 1] = np.nan  # no chord crossed: left out of its row and its column
    view = ContactSizeView(design, ContactSizes(sem_sizes, design_sizes, 5.0), use_opengl=False)
    view.resize(1500, 700)
    view.show()
    QtWidgets.QApplication.processEvents()
    panels = [panel for panel, _, _ in view.maps]
    plots = [panel.map for panel in panels]
    assert [plot.isVisible() for plot in plots] == [True, False, False]  # the area at start, alone
    assert panels[0].rows.isVisible() and not panels[0].columns.isVisible()  # its mean per row; per column on request
    (x0, x1), y_range = plots[0].vb.viewRange()
    low, high = view.position_um.min(axis=0), view.position_um.max(axis=0)
    assert x0 <= low[0] and x1 >= high[0] and y_range[0] <= low[1] and y_range[1] >= high[1]  # every contact
    assert min((x1 - x0) / (high[0] - low[0]), np.ptp(y_range) / (high[1] - low[1])) < 1.2  # filling it one way
    tall = plots[0].height()
    view.columns_box.setChecked(True)  # the mean per column below its map, aligned with it (D189)
    QtWidgets.QApplication.processEvents()
    assert panels[0].columns.isVisible() and plots[0].height() < 0.9 * tall
    left = [vb.mapRectToScene(vb.boundingRect()).left() for vb in (plots[0].vb, panels[0].columns.vb)]
    assert abs(left[0] - left[1]) < 2
    np.testing.assert_allclose(plots[0].vb.viewRange()[1], y_range, atol=0.01)  # y kept, x as wide as the map
    alone = plots[0].width()

    for _ in range(3):  # the maps keep their scale, however often they are shown and hidden
        view.show_boxes[1].setChecked(True)
        QtWidgets.QApplication.processEvents()
        view.show_boxes[1].setChecked(False)
        QtWidgets.QApplication.processEvents()
    view.show_boxes[1].setChecked(True)
    QtWidgets.QApplication.processEvents()
    assert [plot.isVisible() for plot in plots] == [True, True, False]
    assert not (panels[2].rows.isVisible() or panels[2].columns.isVisible())
    assert plots[0].width() < 0.6 * alone  # side by side, no room left for the hidden one
    for plot in plots[:2]:
        np.testing.assert_allclose(plot.vb.viewRange()[1], y_range, atol=0.01)
    np.testing.assert_allclose(panels[1].rows.vb.viewRange()[1], plots[1].vb.viewRange()[1])  # follows the map
    np.testing.assert_allclose(panels[1].columns.vb.viewRange()[0], plots[1].vb.viewRange()[0])
    np.testing.assert_allclose(view.values(1), sem_sizes[:, 1])
    view.draw_maps()
    image = view.maps[0][1].image
    assert (image[..., :3] == 255).all(axis=-1).any()  # white between the contacts

    # Means per row (design y) and per column (design x) of what each map shows, µm from the origin, NaN left out.
    (row_mean, row_um), (column_um, column_mean) = (line.getData() for line in view.profiles[1])
    np.testing.assert_allclose(row_um, (np.arange(0, 10_000, 100.0) - view.origin[1]) / 1000)
    np.testing.assert_allclose(row_mean[1:], 42 + np.arange(0, 20_000, 100.0).mean() * 1e-4)
    np.testing.assert_allclose(row_mean[0], 42 + np.arange(100, 20_000, 100.0).mean() * 1e-4)  # without the NaN
    np.testing.assert_allclose(column_um, (np.arange(0, 20_000, 100.0) - view.origin[0]) / 1000)
    np.testing.assert_allclose(column_mean, 42 + np.arange(0, 20_000, 100.0) * 1e-4)
    assert panels[1].rows.getAxis("bottom").labelText == "xCD (nm)"
    assert not (panels[1].zero.isVisible() or panels[1].column_zero.isVisible())  # they would stretch the CD axis

    view.difference_button.setChecked(True)
    np.testing.assert_allclose(view.values(0), 100.0)
    assert "Area, SEM − design" in plots[0].titleLabel.text
    np.testing.assert_allclose(view.profiles[0][0].getData()[0], 100.0)
    assert panels[0].columns.getAxis("left").labelText == "SEM − design (nm²)"
    assert panels[0].zero.isVisible() and panels[0].column_zero.isVisible()
    figure, graphs = view.shown_graphs()
    assert figure is view.figure and [name for name, _ in graphs] == [
        "Area map", "Area mean per row", "Area mean per column", "xCD map", "xCD mean per row", "xCD mean per column"]
    assert dict(graphs)["xCD map"] == [plots[1], view.maps[1][2]]  # a map comes with its colour bar
    assert dict(graphs)["xCD mean per column"] == [panels[1].columns]
    assert "a 5 nm band of chords" in view.summary.text()
    view.columns_box.setChecked(False)  # hidden again: out of the layout and the image menus, the maps get the height
    QtWidgets.QApplication.processEvents()
    assert not any(panel.columns.isVisible() for panel in panels)
    assert "xCD mean per column" not in dict(view.shown_graphs()[1]) and "xCD mean per row" in dict(view.shown_graphs()[1])
    assert abs(plots[0].height() - tall) < 2

    # Three maps wider than the window widen the figure past it; with one again, it fits the window again.
    view.resize(1000, 700)
    for box in view.show_boxes:
        box.setChecked(True)
    QtWidgets.QApplication.processEvents()
    for box in view.show_boxes[1:]:
        box.setChecked(False)
    QtWidgets.QApplication.processEvents()
    bar = view.maps[0][2]
    assert bar.mapRectToScene(bar.boundingRect()).right() <= view.figure.width()
    view.view_all()  # View All: every contact
    low, high = view.position_um.min(axis=0), view.position_um.max(axis=0)
    (x0, x1), (y0, y1) = plots[0].vb.viewRange()
    assert x0 <= low[0] and x1 >= high[0] and y0 <= low[1] and y1 >= high[1]
    view.close()

    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    tab = ContactSizeTab(result, use_opengl=False)
    assert tab.note.text() == NOT_IMAGES and not tab.run_button.isEnabled()


def test_the_detailed_tile_loading_log_is_off_until_turned_on_and_remembered(tmp_path, monkeypatch):
    """D149: View > Detailed tile-loading log, off by default; on, an image run logs its tile loading in detail."""
    records = write_image_folder(tmp_path)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    window = make_window(tmp_path)
    window.preferences.setValue("settings", '{"layer": 1, "datatype": 0, "detection": "otsu"}')
    assert not window.detail_action.isChecked()
    window.open_folder(str(tmp_path))
    wait(window)
    assert "Loading in detail" not in window.log_view.toPlainText()

    window.detail_action.setChecked(True)
    assert MaskRegWindow(window.preferences, cache_dir=str(tmp_path / "user cache")).detail_action.isChecked()  # kept
    window.restart(from_images=True)  # every tile extracted again, not read from the store (D193)
    wait(window)
    text = window.log_view.toPlainText()
    assert "Loading in detail: the longest wait" in text and "sample tile" in text and "(worker " in text


def test_high_performance_mode_is_off_until_turned_on_warns_and_keeps_the_workers_for_the_next_runs(tmp_path,
                                                                                                    monkeypatch):
    """D151: Analysis > High-performance mode, off by default; turned on, a warning, and remembered; on, the second run
    loads its tiles in the worker the first run started (created and ready before that loading began); turned off,
    the kept workers are ended."""
    records = write_image_folder(tmp_path)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    warned = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda parent, title, text: warned.append(text))
    window = make_window(tmp_path)
    window.preferences.setValue("settings", '{"layer": 1, "datatype": 0, "detection": "otsu"}')
    assert not window.speed_action.isChecked() and window.kept_helpers() is None

    window.speed_action.setChecked(True)
    assert len(warned) == 1 and "worker processes" in warned[0] and "memory" in warned[0]
    assert MaskRegWindow(window.preferences, cache_dir=str(tmp_path / "user cache")).speed_action.isChecked()
    assert len(warned) == 1  # remembered, without a new warning
    window.detail_action.setChecked(True)
    window.open_folder(str(tmp_path))
    wait(window)
    kept = window.helpers
    window.restart(from_images=True)  # every tile extracted again, not read from the store (D193)
    wait(window)
    assert kept is not None and window.helpers is kept
    text = window.log_view.toPlainText()
    assert "kept running for later runs" in text
    assert re.search(r"worker \d+ created -[\d.]+ s, ready -[\d.]+ s", text)  # the second run: started before it

    window.speed_action.setChecked(False)
    assert window.helpers is None and len(warned) == 1
    with pytest.raises(RuntimeError, match="after shutdown"):
        kept.submit(int)


def test_contour_stitching_is_on_the_cpu_until_gpus_are_chosen_remembered_and_given_to_the_run(tmp_path, monkeypatch):
    """D214: Analysis > Contour stitching on lists this PC's GPUs when it opens, the CPU chosen at first; the choice
    is remembered and given to the analysis; without a usable GPU the menu says why."""
    monkeypatch.setattr(release_app, "gpu_names", lambda: (["Card A", "Card A", "Card B"], ""))
    window = make_window(tmp_path)
    assert window.stitch_gpus == 0
    window.fill_gpu_menu()
    actions = window.gpu_menu.actions()
    assert [a.text() for a in actions] == ["CPU only", "1 GPU (Card A)", "2 GPUs (Card A)", "3 GPUs (Card A, Card B)"]
    assert [a.isChecked() for a in actions] == [True, False, False, False]
    actions[2].trigger()
    window.fill_gpu_menu()
    assert window.stitch_gpus == 2 and [a.isChecked() for a in window.gpu_menu.actions()] == [False, False, True, False]
    assert MaskRegWindow(window.preferences, cache_dir=str(tmp_path / "user cache")).stitch_gpus == 2  # remembered

    given = {}

    def analysed(*arguments, **named):
        given.update(named)
        raise ValueError("stopped here")

    monkeypatch.setattr(release_app, "analyse_folder", analysed)
    (tmp_path / "data").mkdir()
    write_contour_folder(tmp_path / "data")
    with pytest.raises(ValueError, match="stopped here"):
        window._analyse_and_save(str(tmp_path / "data"), window.settings(), False, lambda text: None,
                                 lambda fraction, stage: None)
    assert given == {"gpus": 2}

    monkeypatch.setattr(release_app, "gpu_names", lambda: ([], "CuPy is not installed"))
    window.fill_gpu_menu()  # e.g. the preferences of a PC with GPUs, on one without: the CPU
    actions = window.gpu_menu.actions()
    assert [a.text() for a in actions] == ["CPU only", "No GPU to use: CuPy is not installed"]
    assert actions[0].isChecked() and not actions[1].isEnabled()


def test_high_performance_mode_replaces_kept_workers_that_stopped_working_and_ends_them_on_closing(tmp_path,
                                                                                                   monkeypatch):
    """D151: a kept worker that ended breaks the kept set: that run fails and says so, the next one starts new
    workers; closing MaskReg ends the kept ones."""
    records = write_image_folder(tmp_path)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: None)
    failed = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args: failed.append(args[2]))
    window = make_window(tmp_path)
    window.preferences.setValue("settings", '{"layer": 1, "datatype": 0, "detection": "otsu"}')
    window.speed_action.setChecked(True)
    window.detail_action.setChecked(True)
    window.open_folder(str(tmp_path))
    wait(window)
    worker = int(re.search(r"worker (\d+) created", window.log_view.toPlainText()).group(1))
    os.kill(worker, signal.SIGTERM)  # that worker process ended at once, as by Task Manager's End task

    window.restart(from_images=True)  # every tile extracted again, not read from the store (D193)
    wait(window)
    assert len(failed) == 1 and window.helpers is None
    assert "!! The kept worker processes stopped working: the next run starts new ones" in \
        window.log_view.toPlainText()
    window.restart(from_images=True)
    wait(window)
    assert len(failed) == 1 and window.helpers is not None
    kept = window.helpers
    window.close()
    assert window.helpers is None
    with pytest.raises(RuntimeError, match="after shutdown"):
        kept.submit(int)


def test_cancel_stops_a_run_saves_nothing_and_the_next_run_works(tmp_path, monkeypatch):
    """D152: Cancel in the status bar during the tile loading: the run stops (no error box), nothing is shown or
    saved, the status bar and log say it was cancelled; opening the folder again analyses it."""
    records = write_image_folder(tmp_path)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    failed = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args: failed.append(args[2]))
    window = make_window(tmp_path)
    window.preferences.setValue("settings", '{"layer": 1, "datatype": 0, "detection": "otsu"}')
    assert window.status.cancel_button.isHidden()

    window.open_folder(str(tmp_path))
    assert not window.status.cancel_button.isHidden()
    end = time.time() + 60
    while "Loading tile" not in window.status.stage.text() and time.time() < end:
        pg.mkQApp().processEvents()
        time.sleep(0.01)
    window.cancel_job()
    assert window.status.cancel_button.text() == "Cancelling..." and not window.status.cancel_button.isEnabled()
    wait(window)
    assert failed == [] and window.result is None and not (tmp_path / CACHE_NAME).exists()
    assert window.status.idle.text() == f"Opening {tmp_path.name}: cancelled" and window.status.cancel_button.isHidden()
    assert f"Opening {tmp_path.name}: cancelled" in window.log_view.toPlainText()
    assert not window.actions["restart"].isEnabled()  # nothing shown, so nothing to restart

    window.open_folder(str(tmp_path))
    wait(window)
    assert failed == [] and window.result is not None and (tmp_path / CACHE_NAME).is_file()
    window.close()


def test_load_contours_stopped_by_its_progress_reads_no_more_tiles(tmp_path, monkeypatch):
    """D152: when progress raises (MaskReg's Cancel), the tiles not started are dropped at once (one worker: the tile
    done and at most the one in hand of the 4 are read). Not left to the garbage collector: with pool.map they were
    dropped only once nothing held the traceback, so a pool shut down on the way out (normal mode) read them all."""
    from concurrent.futures import ThreadPoolExecutor
    from affine_ransac.release import analysis as release_analysis
    records = write_image_folder(tmp_path)
    result = analyse_folder(tmp_path, "images", IMAGE_SETTINGS, records, log=lambda line: None)
    read, original = [], release_analysis._tile_contours
    monkeypatch.setattr(release_analysis, "_tile_contours", lambda *args: read.append(1) or original(*args))

    def stop(fraction, stage):
        raise release_app.Cancelled
    with ThreadPoolExecutor(1) as pool, pytest.raises(release_app.Cancelled) as stopped:  # traceback kept
        read_contours(result, stop, pool=pool)
    assert stopped.traceback and len(read) <= 2


def test_the_contact_size_tab_is_hidden_until_turned_on_and_measures_on_the_tiles_of_a_run(tmp_path, monkeypatch):
    records = write_image_folder(tmp_path)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    window = make_window(tmp_path)
    window.preferences.setValue("settings", '{"layer": 1, "datatype": 0, "detection": "otsu"}')
    window.open_folder(str(tmp_path))
    wait(window)
    assert not window.size_action.isChecked() and window.centralWidget().count() == 2  # hidden by default
    assert window.result.tiles is None  # so the run did not keep its tiles

    window.size_action.setChecked(True)
    tabs, tab = window.centralWidget(), window.size_tab
    assert tabs.tabText(2) == "Contact size" and tabs.currentWidget() is tab
    assert not tab.run_button.isEnabled() and tab.note.text() == NEEDS_TILES
    assert MaskRegWindow(window.preferences, cache_dir=str(tmp_path / "user cache")).size_action.isChecked()  # kept

    window.restart()  # with the tab on, the run keeps its tiles
    wait(window)
    tab = window.size_tab
    assert window.result.tiles is not None and tab.run_button.isEnabled()
    tab.roi.setValue(5.0)
    tab.run_button.click()
    assert window.busy and not window.size_action.isEnabled()
    wait(window)
    assert tab.view is not None and window.result.contact_sizes.roi_width_nm == 5.0
    reopened, _ = load_cache(tmp_path, str(tmp_path / "user cache"))
    np.testing.assert_array_equal(reopened.contact_sizes.sem, window.result.contact_sizes.sem)

    measured = window.result
    window.open_folder(str(tmp_path))  # the saved result, with its sizes; the last run's tiles let go first
    assert measured.tiles is None
    wait(window)
    tab = window.size_tab
    assert tab.view is not None and tab.roi.value() == 5.0 and not tab.run_button.isEnabled()

    window.restart()
    wait(window)
    window.size_action.setChecked(False)  # hidden again: the tab goes, and the tiles with it
    assert window.size_tab is None and window.centralWidget().count() == 2 and window.result.tiles is None


def write_folder_measuring_nothing(folder):
    """The image folder of write_image_folder with its tiles three times as far apart (no overlaps, so each stitching
    places only its first tile) and no .oas for the first tile (flagged): no tile can be measured."""
    records = write_image_folder(folder)
    for r in records:
        r.center_x_nm, r.center_y_nm = 3 * r.center_x_nm, 3 * r.center_y_nm
    records[0].oas_path = None
    return records


NOT_MEASURED = {0: "design tone not matched (flagged)", 1: "SEM tile not stitched", 2: "SEM tile not stitched",
                3: "SEM tile not stitched"}


def test_a_run_that_measures_no_contact_fails_with_what_it_found(tmp_path):
    records = write_folder_measuring_nothing(tmp_path)
    with pytest.warns(UserWarning), pytest.raises(AnalysisFailed, match="Only 0 measured contact") as failed:
        analyse_folder(tmp_path, "images", IMAGE_SETTINGS, records, log=lambda line: None)
    error = failed.value
    assert error.not_measured == NOT_MEASURED
    r = error.result
    assert r.moving is None and len(r.design_nm) == 0 and r.image_paths == [str(rec.image_path) for rec in records]
    assert all(len(points) > 40 for points in r.sem_points) and len(r.stitch.unplaced) == 3


def test_a_failed_run_shows_its_tiles_on_the_stitching_tab_and_saves_nothing(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    records = write_folder_measuring_nothing(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args: shown.append(args[2]))
    window = make_window(tmp_path)
    window.preferences.setValue("settings", '{"layer": 1, "datatype": 0, "detection": "otsu"}')
    window.open_folder(str(data))
    wait(window)

    tabs = window.centralWidget()
    assert [tabs.tabText(k) for k in range(tabs.count())] == ["Stitching"]  # nothing measured, nothing else to show
    assert shown[0].startswith("Only 0 measured contact(s). The Stitching tab shows")
    assert "ANALYSIS FAILED, nothing saved" in window.status.idle.text() and window.actions["restart"].isEnabled()
    assert not (data / CACHE_NAME).exists() and window.recent_folders() == []

    view = window.stitching_view
    layer, box = view.layers["Tiles not measured"], view.boxes["Tiles not measured"]
    assert not box.isChecked() and not layer.isVisible()  # off at start, like the other failure markers
    box.setChecked(True)
    assert layer.isVisible() and len(layer.opts["x0"]) == 4  # four hatched boxes
    assert "4 of 4 tiles not measured" in view.status.text() and "SEM tile not stitched (3)" in view.status.text()
    assert view.tiles_at(window.result.centers[1]) == "T1 (not measured: SEM tile not stitched)"

    window.load_images()  # the SEM images and the design load as for any result
    wait(window)
    assert len(view.image_items) == 4
    window.load_design()
    wait(window)
    assert [k for k, _ in view.design_items] == [1, 2, 3]  # the first tile has no .oas

    window.set_gpu(False)  # drawn again: still the failed run, with its images and design
    assert window.centralWidget().count() == 1 and len(window.stitching_view.image_items) == 4
    assert "Tiles not measured" in window.stitching_view.boxes
    window.size_action.setChecked(True)  # no Contact size tab: no contact was measured
    assert window.centralWidget().count() == 1 and window.size_tab is None


def add_noise(records, sigma: float, seed: int = 0):
    """Gaussian noise of sigma grey levels added to the folder's images (saved again as JPEG), like a real SEM's."""
    rng = np.random.default_rng(seed)
    for r in records:
        image = load_sem_image(r.image_path).astype(float)
        noisy = np.clip(image + rng.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)
        cv2.imencode(".jpg", noisy, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(r.image_path))


def test_noisy_images_keep_their_contacts_by_default(tmp_path):
    """D103: on noisy images real contacts stand out by only a few noise sigma, so the contrast check at its old
    default (5) dropped every one. The check is off unless asked for, and says so (!!) when it empties tiles."""
    records = write_image_folder(tmp_path)
    add_noise(records, 30.0)  # the contacts stay plain to see
    settings = replace(DEFAULTS, layer=1, datatype=0, detection="otsu")
    assert settings.min_contrast == 0

    result = analyse_folder(tmp_path, "images", settings, records, log=lambda line: None)
    assert all(len(points) > 40 for points in result.sem_points) and len(result.design_nm) > 150

    with pytest.raises(ValueError, match="No design tone matched the SEM in the sample tiles"):
        analyse_folder(tmp_path, "images", replace(settings, min_contrast=5.0), records, log=lambda line: None)
    r = records[0]
    tile = process_tile(r.image_path, r.oas_path, (r.center_x_nm, r.center_y_nm), (r.fov_x_nm, r.fov_y_nm), (1, 0),
                        detection="otsu", min_contrast=5.0)
    assert tile.low_contrast > 40 and len(tile.refined.centers) == 0
    assert contrast_summary([tile], ["T0"], 5.0).startswith("!! Contrast check")


def test_the_log_shows_steps_problems_and_numbers_at_a_glance(tmp_path):
    """D148: a step's heading bold on a grey band, problems and tracebacks red on a pale red band, warnings amber,
    numbers bold (not those in names), the time grey; the text is as logged."""
    window = make_window(tmp_path)
    messages = ["=== Opening E:/data/Chip1-1-3", "Result saved: E:/Chip1-1-3/run_12.npz, 247 overlaps, 1.5 nm",
                "!! 2 tile(s) not stitched: [17, 18]", "Warning: Mean of empty slice",
                "Traceback (most recent call last):\n  File x\nValueError: no tile matched\n"]
    for text in messages:
        window.log(text)
    document = window.log_view.document()
    lines = [document.findBlockByNumber(i) for i in range(document.blockCount())]
    # The time (grey) before a message's first line only; no empty line after the traceback's last newline.
    assert [line.text()[11:] if line.text().startswith("[") else line.text() for line in lines] == \
        messages[:4] + ["Traceback (most recent call last):", "  File x", "ValueError: no tile matched"]

    def band(line):
        brush = line.blockFormat().background()
        return None if brush.style() == QtCore.Qt.BrushStyle.NoBrush else brush.color().name()

    def look(line, word, after_time=True):
        """Colour and boldness of the word's first character (searched after the time: it holds numbers too)."""
        start = 11 if after_time and line.text().startswith("[") else 0
        cursor = QtGui.QTextCursor(line)
        cursor.setPosition(line.position() + line.text().index(word, start) + 1)
        return cursor.charFormat().foreground().color().name(), cursor.charFormat().font().bold()

    red = style.PROBLEM_BAND
    assert [band(line) for line in lines] == [style.HEADING_BAND, None, red, None, red, red, red]
    assert look(lines[0], "Opening") == (style.TEXT, True)
    assert look(lines[1], "[", after_time=False) == (style.MUTED, False)
    assert look(lines[1], "247") == look(lines[1], "1.5 nm") == (style.TEXT, True)
    assert look(lines[1], "overlaps") == look(lines[1], "1-1-3") == look(lines[1], "12.npz") == (style.TEXT, False)
    assert look(lines[2], "17") == (style.PROBLEM, True) and look(lines[2], "tile") == (style.PROBLEM, False)
    assert look(lines[3], "Mean") == (style.CAUTION, False)
    assert look(lines[6], "ValueError") == (style.PROBLEM, False)
    window.close()


def test_the_spectrum_window_measures_a_picked_peak_and_draws_markers_on_request():
    """D173: a profile's spectrum, its markers off at start; a click on the spectrum circles the peak nearest to it
    and names its period, its amplitude and the periods it may have folded from; a click on it drops it."""
    from affine_ransac.release.spectrum_window import SpectrumWindow
    style.setup()
    pg.mkQApp()
    position = np.arange(0.0, 20_000.0, 50.0) + 5e5
    values = 0.6 * np.sin(2 * np.pi * position / 400.0)
    window = SpectrumWindow(None, "dy mean per row", "all 2 stripes, every L/S centre", "y", position[::-1],
                            values[::-1], style.DY, 2600.0)
    window.show()
    settle()
    np.testing.assert_array_equal(window.position, position)  # from the lowest up
    bottom, top = window.spectrum.getAxis("bottom"), window.spectrum.getAxis("top")  # D177: the period at the bottom
    assert (bottom.labelText, top.labelText) == ("period (nm)", "frequency (cycles per µm)") and top.isVisible()
    assert bottom.tickStrings([2.0, 10.0], 1, 2.0) == ["500", "100"] and top.tickStrings([2.0, 10.0], 1, 2.0) == ["2", "10"]
    assert not any(line.isVisible() for line in window.limit_lines + window.image_lines)
    window.limit_box.setChecked(True)
    assert window.limit_lines[0].isVisible() and window.limit_lines[0].value() == pytest.approx(10.0)  # per µm
    window.image_box.setChecked(True)
    np.testing.assert_allclose([line.value() for line in window.image_lines], np.arange(1, 27) / 2.6)
    assert all(line.isVisible() for line in window.image_lines)

    class Click:
        def __init__(self, period_nm):
            self.position = window.spectrum.vb.mapViewToScene(QtCore.QPointF(1000 / period_nm, 0.1))

        def scenePos(self):
            return self.position

        def button(self):
            return QtCore.Qt.MouseButton.LeftButton

        def double(self):
            return False

    window.clicked(Click(405.0))  # beside the peak
    (picked,) = window.marked
    assert abs(1 / picked - 400.0) < 0.5
    (label,) = window.labels
    assert label.toPlainText() == "period 400 nm, amplitude 0.60 nm\nor folded from 57.1, 44.4, 26.7, 23.5 nm"
    np.testing.assert_allclose(window.marks.getData()[0], [1000 * picked])
    window.clicked(Click(401.0))
    assert window.marked == [] and window.labels == []
    window.close()


def test_a_click_marks_a_peak_and_a_double_click_removes_it():
    """D180: a click marks the peak nearest to it, circled on the line with its period and amplitude, and removes
    nothing; a click on the circle drops the mark. A double click removes the peak's sine; its circle, dashed, stays
    where the peak stood, also with the profile's line hidden. A click on it then does nothing; another double click
    puts it back, marked. A click on the legend (to hide or show a line) marks nothing (D176)."""
    from pyqtgraph.Qt import QtTest

    from affine_ransac.release.spectrum_window import SpectrumWindow
    style.setup()
    pg.mkQApp()
    position = np.arange(0.0, 20_000.0, 50.0)
    values = 0.6 * np.sin(2 * np.pi * position / 400.0)
    window = SpectrumWindow(None, "dy mean per row", "all stripes, every L/S centre", "y", position, values, style.DY,
                            None)
    window.show()
    settle()
    view = window.figure.viewport()

    def press(point, double=False):
        """The mouse events a Qt widget gets from a click, or from a double click: the second press comes as a double
        click (QTBUG-25831)."""
        QtTest.QTest.mouseMove(view, point)
        T, left, none = QtCore.QEvent.Type, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton
        steps = [(T.MouseButtonPress, left), (T.MouseButtonRelease, none)]
        for kind, buttons in steps + ([(T.MouseButtonDblClick, left), (T.MouseButtonRelease, none)] if double else []):
            QtWidgets.QApplication.sendEvent(view, QtGui.QMouseEvent(
                kind, QtCore.QPointF(point), QtCore.QPointF(view.mapToGlobal(point)), QtCore.Qt.MouseButton.LeftButton,
                buttons, QtCore.Qt.KeyboardModifier.NoModifier))
        settle()

    def click(period_nm, height=0.1, double=False):
        press(window.figure.mapFromScene(window.spectrum.vb.mapViewToScene(QtCore.QPointF(1000 / period_nm, height))),
              double)

    def click_legend(name):
        (sample,) = [s for s, label in window.spectrum.legend.items if label.text == name]
        press(window.figure.mapFromScene(sample.mapToScene(sample.boundingRect().center())))

    def circle():
        (spot,) = window.marks.points()
        return spot.pos().x(), spot.pos().y(), spot.pen().style()

    click_legend("profile")  # inside the spectrum: it used to pick a peak there too
    assert not window.profile_spectrum.isVisible() and window.marked == [] == window.removed
    click_legend("profile")
    assert window.profile_spectrum.isVisible()

    click(405.0)
    (peak,) = window.marked
    assert abs(1 / peak - 400.0) < 0.5 and window.removed == [] and not window.remainder_spectrum.isVisible()
    np.testing.assert_array_equal(window.remainder, window.values)  # nothing removed
    x, y, line = circle()
    assert x == pytest.approx(1000 * peak) and y == pytest.approx(0.6, abs=0.01)  # on the peak's top
    assert line == QtCore.Qt.PenStyle.SolidLine
    assert window.labels[0].toPlainText().startswith("period 400 nm, amplitude 0.60 nm\n")
    click(1 / peak, height=y)  # on the circle itself
    assert window.marked == [] and window.labels == []

    click(405.0, double=True)
    assert window.marked == [] and len(window.removed) == 1 and abs(1 / window.removed[0] - 400.0) < 0.5
    assert window.remainder_spectrum.isVisible() and np.abs(window.remainder).max() < 0.01
    x, y, line = circle()
    assert y == pytest.approx(0.6, abs=0.01) and line == QtCore.Qt.PenStyle.DashLine  # where the peak stood
    assert window.labels[0].toPlainText().startswith("removed: period 400 nm, amplitude 0.60 nm\n")
    click_legend("profile")
    assert not window.profile_spectrum.isVisible() and circle()[1] == pytest.approx(y)
    click(405.0)  # a click on a removed peak does nothing
    assert len(window.removed) == 1 and window.marked == []
    click(405.0, double=True)  # put back, marked
    assert window.removed == [] and len(window.marked) == 1 and not window.remainder_spectrum.isVisible()
    np.testing.assert_array_equal(window.remainder, window.values)
    assert circle()[2] == QtCore.Qt.PenStyle.SolidLine
    window.close()


def test_a_label_takes_the_nearest_free_spot_inside_the_graph():
    """D181: a label hangs from its peak's top on the side asked for, moved sideways into the graph if it sticks out;
    in the way of something, it slides past it down, up, right or left, to the spot that sticks out of the graph
    least, then the nearest."""
    from affine_ransac.release.spectrum_window import free_spot
    R, P = QtCore.QRectF, QtCore.QPointF
    bounds, size = R(0, 0, 400, 100), QtCore.QSizeF(100, 30)
    assert free_spot(P(50, 10), size, [], bounds, left=False) == R(50, 10, 100, 30)
    assert free_spot(P(350, 10), size, [], bounds, left=True) == R(250, 10, 100, 30)
    assert free_spot(P(350, 10), size, [], bounds, left=False) == R(300, 10, 100, 30)  # into the graph
    assert free_spot(P(50, 10), size, [R(40, 30, 120, 10)], bounds, left=False) == R(50, 42, 100, 30)  # slid down
    # A block from the top to 70: below it the label would stick out by 2, above it and on its left far more.
    assert free_spot(P(50, 10), size, [R(40, 0, 120, 70)], bounds, left=False) == R(162, 10, 100, 30)


def test_the_labels_of_close_peaks_keep_apart_and_a_drag_moves_one():
    """D181: a label alone hangs from its peak's top; the labels of peaks close together overlap neither each other
    nor the other's circle. A drag moves a label and marks nothing, as does a click on it; a thin line then joins it
    to its circle, it keeps its place beside its peak when the graph is zoomed, and the other labels make room for
    it. A dropped mark forgets where its label was put."""
    from pyqtgraph.Qt import QtTest

    from affine_ransac.release.spectrum_window import CIRCLE_PX, SpectrumWindow
    style.setup()
    pg.mkQApp()
    position = np.arange(0.0, 20_000.0, 50.0)
    values = 0.6 * np.sin(2 * np.pi * position / 400.0) + 0.5 * np.sin(2 * np.pi * position / 430.0)
    window = SpectrumWindow(None, "dy mean per row", "all stripes, every L/S centre", "y", position, values, style.DY,
                            None)
    window.show()
    settle()
    view, scene = window.figure.viewport(), window.spectrum.vb

    def send(kind, point, buttons):
        QtWidgets.QApplication.sendEvent(view, QtGui.QMouseEvent(
            kind, QtCore.QPointF(point), QtCore.QPointF(view.mapToGlobal(point)), QtCore.Qt.MouseButton.LeftButton,
            buttons, QtCore.Qt.KeyboardModifier.NoModifier))

    def drag(label, by):
        """Press on the label, move by this many screen pixels, release. pyqtgraph drops a move that comes less than
        10 ms after the one before (its mouseRateLimit)."""
        T, left, none = QtCore.QEvent.Type, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.NoButton
        start = window.figure.mapFromScene(label.sceneBoundingRect().center())
        QtTest.QTest.mouseMove(view, start)
        send(T.MouseButtonPress, start, left)
        for k in range(1, 6):
            QtTest.QTest.qWait(15)
            send(T.MouseMove, start + by * k / 5, left)
        send(T.MouseButtonRelease, start + by, none)
        settle()

    def circles():
        return [QtCore.QRectF(scene.mapViewToScene(spot.pos()) - QtCore.QPointF(CIRCLE_PX / 2, CIRCLE_PX / 2),
                              QtCore.QSizeF(CIRCLE_PX, CIRCLE_PX)) for spot in window.marks.points()]

    def leaders():
        x = window.leaders.getData()[0]
        return 0 if x is None else len(x) // 2

    def assert_apart():
        boxes = [label.sceneBoundingRect() for label in window.labels]
        assert not boxes[0].intersects(boxes[1])
        for box, other in zip(boxes, circles()[::-1]):  # each label clear of the other peak's circle
            assert not box.intersects(other)

    window.click_at(1 / 400.0, 1e-5)
    settle()
    (alone,) = window.labels
    assert (alone.sceneBoundingRect().topLeft() - circles()[0].center()).manhattanLength() < 1  # hanging from its top
    assert leaders() == 0
    window.click_at(1 / 430.0, 1e-5)
    settle()
    assert len(window.marked) == 2 and abs(1 / window.marked[1] - 430.0) < 1
    assert abs(circles()[0].center().x() - circles()[1].center().x()) < 30  # close: they used to overlap
    assert_apart()

    marked = list(window.marked)
    first = window.labels[0]
    before = first.sceneBoundingRect().topLeft()
    tap = window.figure.mapFromScene(first.sceneBoundingRect().center())
    QtTest.QTest.mouseMove(view, tap)
    send(QtCore.QEvent.Type.MouseButtonPress, tap, QtCore.Qt.MouseButton.LeftButton)
    send(QtCore.QEvent.Type.MouseButtonRelease, tap, QtCore.Qt.MouseButton.NoButton)
    settle()
    assert window.marked == marked and first.sceneBoundingRect().topLeft() == before  # a click on a label: nothing
    drag(first, QtCore.QPoint(40, 120))
    assert window.marked == marked and window.removed == []  # the drag marked nothing
    moved = first.sceneBoundingRect().topLeft()
    assert (moved - before - QtCore.QPointF(40, 120)).manhattanLength() < 1
    assert leaders() >= 1  # a line to the label set apart
    assert_apart()

    offset = moved - circles()[0].center()
    window.spectrum.setXRange(1.5, 3.5, padding=0)  # per µm
    settle()
    assert (first.sceneBoundingRect().topLeft() - circles()[0].center() - offset).manhattanLength() < 1
    assert_apart()

    second = window.labels[1]
    drag(second, (first.sceneBoundingRect().topLeft() - second.sceneBoundingRect().topLeft()).toPoint())
    assert window.marked == marked and len(window.dragged) == 2  # both put by hand: they may overlap
    window.click_at(window.marked[1], 1e-5)  # drop the second mark, then mark it again
    assert window.marked == marked[:1] and list(window.dragged) == marked[:1]
    window.click_at(1 / 430.0, 1e-5)
    settle()
    assert list(window.dragged) == marked[:1]
    assert_apart()
    window.close()


def test_every_profile_opens_its_frequency_analysis(tmp_path):
    """D173: a button over the top-right corner of every mean per row and per column (shown while it is), and an entry
    in its right-click menu, open the profile as shown in a window of its own, with the tiles' step along its axis."""
    from affine_ransac.release.spectrum_window import SpectrumWindow
    from affine_ransac.release.views import image_step
    style.setup()
    pg.mkQApp()
    write_contour_folder(tmp_path)
    with pytest.warns(UserWarning):
        result = analyse_folder(tmp_path, "contour CSV", Settings(), log=lambda line: None)
    view = RegistrationView(result, use_opengl=False)
    view.resize(1400, 900)
    view.show()
    settle()
    profiles = [plot for panel in view.panels for plot in (panel.rows, panel.columns)]
    assert [button.plot for button in view.spectrum_buttons] == profiles
    for button in view.spectrum_buttons:
        assert button.isVisible() == button.plot.isVisible() == (button.plot not in [p.columns for p in view.panels])
        assert "Frequency analysis..." in [action.text() for action in button.plot.vb.menu.actions()]
        if button.isVisible():
            corner = view.figure.mapFromScene(button.plot.sceneBoundingRect()).boundingRect().topRight()
            assert (button.geometry().topRight() - corner).manhattanLength() <= 6
    # The tiles sit 2600 nm apart (their centres from the contacts they hold, a little less along x here).
    assert image_step(result, 0) == pytest.approx(2600, abs=30) and image_step(result, 1) == pytest.approx(2600, abs=30)

    view.spectrum_buttons[profiles.index(view.maps[1][0].rows)].click()  # dy mean per row
    (window,) = view.findChildren(SpectrumWindow)
    assert window.windowTitle() == "Frequency analysis: dy mean per row" and window.isVisible()
    np.testing.assert_allclose(window.position, view.row_y)
    np.testing.assert_allclose(window.values, view.row_mean[:, 1])
    assert window.image_box.isEnabled() and len(window.image_lines) > 0
    window.close()

    view.values.setCurrentIndex(1)  # grid average: the profile as shown
    view.open_spectrum(view.arrow_panel, "columns")
    window = [w for w in view.findChildren(SpectrumWindow) if w.isVisible()][-1]
    assert window.windowTitle() == "Frequency analysis: dr mean per column"
    np.testing.assert_allclose(window.values, view.column_mean[np.argsort(view.column_x), 2])
    assert "grid average" in window.findChildren(QtWidgets.QLabel)[0].text()
    view.close()


def test_the_spectrum_window_removes_the_slow_part_and_the_picked_sines():
    """D174: Remove slow part takes the running median out, leaving the sine; a picked peak's sine is removed too,
    fitted on what the slow part leaves; without the slow part removed, removing the sine leaves the sawtooth. The part
    removed is drawn over the profile; what is left and its spectrum below, named in the legend."""
    from affine_ransac import spectrum
    from affine_ransac.release.spectrum_window import SpectrumWindow
    style.setup()
    pg.mkQApp()
    position = np.arange(0.0, 39_000.0, 50.0)
    sawtooth = 1.5 * ((position % 13_000) / 13_000 - 0.5)
    values = sawtooth + 0.3 * np.sin(2 * np.pi * position / 410.0) + np.random.default_rng(0).normal(0, 0.02,
                                                                                                    len(position))
    window = SpectrumWindow(None, "dy mean per row", "all stripes, every L/S centre", "y", position, values, style.DY,
                            None)
    window.show()
    settle()
    legend = lambda plot: [label.text for _, label in plot.legend.items]
    assert not window.removed_line.isVisible() and not window.remainder_spectrum.isVisible()
    assert legend(window.spectrum) == ["profile"] and legend(window.profile) == ["profile"]
    np.testing.assert_allclose(window.remainder_line.getData()[1], values)
    assert not window.image_box.isEnabled()

    assert window.window.value() == 1.0  # 20 rows of 50 nm
    window.window.setValue(2.05)  # five periods of the sine: a shorter median takes part of it
    window.slow_box.setChecked(True)
    slow = spectrum.running_median(position, values, 2050.0)
    np.testing.assert_allclose(window.removed_line.getData()[1], slow)
    np.testing.assert_allclose(window.remainder_line.getData()[1], values - slow)
    assert window.removed_line.isVisible() and window.remainder_spectrum.isVisible()
    assert legend(window.spectrum) == ["profile", "after removal"] and legend(window.profile) == ["profile", "removed"]
    top = window.frequency[np.argmax(window.remainder_amplitude)]  # the sine, once the sawtooth is out
    window.click_at(top, 1e-5, double=True)
    (picked,) = window.removed
    assert abs(1 / picked - 410) < 1 and window.fitted[0] == pytest.approx(0.3, abs=0.02)
    sine = spectrum.fit_sines(position, values - slow, [picked])[1]
    np.testing.assert_allclose(window.removed_line.getData()[1], slow + sine)
    assert spectrum.amplitude_spectrum(position, window.remainder, picked) < 1e-9  # none of it left

    window.slow_box.setChecked(False)  # the sine alone removed: the sawtooth is left
    np.testing.assert_allclose(window.remainder, values - spectrum.fit_sines(position, values, [picked])[1])
    assert np.corrcoef(window.remainder, sawtooth)[0, 1] > 0.99
    window.window.setValue(2.0)  # changes nothing while the slow part is not removed
    np.testing.assert_allclose(window.remainder, values - spectrum.fit_sines(position, values, [picked])[1])
    window.click_at(picked, 1e-5, double=True)  # put back, marked
    assert window.removed == [] and window.marked == [picked] and not window.remainder_spectrum.isVisible()
    window.close()


def test_the_spectrum_window_offers_an_fft_and_a_straight_line_per_ramp():
    """D175: the spectrum by FFT of the profile resampled evenly, for comparison (picked peaks still measured by least
    squares); the slow part as a straight line per ramp, its wiggle height at start half the profile's range. The
    tab's Auto (8 x the row-to-row noise) found no ramp here: a sine of four rows per period moves a lot between
    rows."""
    from affine_ransac import spectrum
    from affine_ransac.registration import largest_ramp, noise_sigma
    from affine_ransac.release.spectrum_window import SpectrumWindow
    style.setup()
    pg.mkQApp()
    position = np.arange(0.0, 39_000.0, 50.0)
    sawtooth = 1.5 * ((position % 13_000) / 13_000 - 0.5)
    values = sawtooth + 0.25 * np.sin(2 * np.pi * position / 205.0)
    assert largest_ramp(values, 8 * noise_sigma(values)) == (0, len(values) - 1)  # Auto: one ramp, no sawtooth
    window = SpectrumWindow(None, "dy mean per row", "all stripes, every L/S centre", "y", position, values, style.DY,
                            None)
    window.show()
    settle()
    assert window.method.currentIndex() == 0 and window.window.isEnabled() and not window.wiggle.isEnabled()
    window.method.setCurrentIndex(1)
    frequency, amplitude = spectrum.fft_spectrum(position, values)
    np.testing.assert_allclose(window.profile_spectrum.getData()[1], amplitude)
    np.testing.assert_allclose(window.profile_spectrum.getData()[0], 1000 * frequency)

    window.slow_method.setCurrentIndex(1)
    assert window.wiggle.isEnabled() and not window.window.isEnabled()
    assert window.wiggle.value() == round(np.ptp(values) / 2, 2)
    window.slow_box.setChecked(True)
    slow = spectrum.line_per_ramp(position, values, window.wiggle.value())
    np.testing.assert_allclose(window.removed_line.getData()[1], slow)
    assert np.corrcoef(slow, sawtooth)[0, 1] > 0.99  # the sawtooth found
    np.testing.assert_allclose(window.remainder_spectrum.getData()[1], spectrum.fft_spectrum(position, values - slow)[1])
    window.click_at(frequency[np.argmax(spectrum.fft_spectrum(position, values - slow)[1])], 1e-5, double=True)
    (picked,) = window.removed
    assert abs(1 / picked - 205) < 0.2 and window.fitted[0] == pytest.approx(0.25, abs=0.01)
    window.wiggle.setValue(0.5)
    np.testing.assert_allclose(window.removed_line.getData()[1],
                               spectrum.line_per_ramp(position, values, 0.5)
                               + spectrum.fit_sines(position, values - spectrum.line_per_ramp(position, values, 0.5),
                                                    [picked])[1])
    window.method.setCurrentIndex(0)  # back to Lomb–Scargle: the pick is kept
    assert window.removed == [picked] and len(window.profile_spectrum.getData()[0]) == len(
        spectrum.frequency_grid(position))
    window.close()


def test_the_spectrum_window_shows_the_folded_copies_past_the_limit_on_request():
    """D179: off at start; ticked, both spectra run down to the period asked for (100 nm at start), past the limit on a
    shaded band, where a peak shows again at each period it may have folded from. A pick there names the peak below
    the limit and the other copies; unticked, the spectra end at the limit and a pick past it is dropped."""
    from affine_ransac import spectrum
    from affine_ransac.release.spectrum_window import SpectrumWindow
    style.setup()
    pg.mkQApp()
    position = np.arange(0.0, 40_000.0, 100.0)  # a 200 nm pitch: line and space centres every 100 nm
    values = 0.5 * np.sin(2 * np.pi * position / 130.0)  # shows at 433 nm
    window = SpectrumWindow(None, "dy mean per row", "all stripes, every L/S centre", "y", position, values, style.DY,
                            None)
    window.show()
    settle()
    assert not window.extend_box.isChecked() and window.shortest.value() == 100.0 and not window.band.isVisible()
    assert window.profile_spectrum.getData()[0].max() < 5.0  # cycles per µm: the limit, a 200 nm period

    window.extend_box.setChecked(True)
    assert window.band.isVisible() and window.band.getRegion() == pytest.approx((5.0, 10.0))
    np.testing.assert_allclose(window.profile_spectrum.getData()[0], 1000 * spectrum.frequency_grid(position, 0.01))
    frequency, amplitude = window.profile_spectrum.getData()
    for period in (433.3, 130.0):
        assert amplitude[np.abs(1000 / frequency - period) < 2].max() == pytest.approx(0.5, abs=0.01)
    window.click_at(1 / 130.0, 1e-5, double=True)
    (picked,) = window.removed
    assert abs(1 / picked - 130.0) < 0.2 and window.fitted[0] == pytest.approx(0.5, abs=0.01)
    assert window.labels[0].toPlainText() == ("removed: period 130 nm, amplitude 0.50 nm\n"
                                              "a copy of 433 nm, as are 81.2, 56.5, 44.8 nm")
    assert np.abs(window.remainder).max() < 0.01  # the same sine as at 433 nm: all of it removed

    window.method.setCurrentIndex(1)  # the FFT runs past the limit too
    assert window.profile_spectrum.getData()[0].max() == pytest.approx(10.0)
    window.shortest.setValue(120.0)  # 130 nm still shown
    assert window.band.getRegion() == pytest.approx((5.0, 1000 / 120.0)) and window.removed == [picked]
    window.extend_box.setChecked(False)
    assert not window.band.isVisible() and window.removed == [] and window.profile_spectrum.getData()[0].max() <= 5.0
    window.close()
