"""MaskReg's two calibrations and the choosers on its tabs (D195): the RANSAC affine as a second calibration, the
Stitching tab's Method and the Registration tab's Calibration. Synthetic folders: they show what the code does,
nothing about the real images."""

import csv
import json
import os
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtCore, QtWidgets

from affine_ransac.analysis import CALIBRATIONS, RANSAC_AFFINE, saved_settings
from affine_ransac.fitting.ransac import ransac_affine
from affine_ransac.geometry.affine import apply_affine
from affine_ransac.registration import error_summary, row_means
from affine_ransac.release import analysis as release_analysis
from affine_ransac.release import app as release_app, style
from affine_ransac.release.agent import review
from affine_ransac.release.analysis import (CALIBRATION, DEFAULTS, PARAMETERS, RANSAC_THRESHOLD_NM, AnalysisFailed,
                                           calibrated, calibration_only, ransac_calibration, recalibrated,
                                           tile_affines, window_affine)
from affine_ransac.release.cache import CACHE_NAME, cache_paths, load_cache, save_cache
from affine_ransac.release.parameters_dialog import SECTIONS, USER_PARAMETERS, ParametersDialog, read_sets
from affine_ransac.release.views import RegistrationView, StitchingView
from test_horizontal_ls import SETTINGS as LS_SETTINGS, line_space_tile
from test_release import SHORT, analysed_scan, make_window, row_steps, wait, write_folder_measuring_nothing
from test_release_store import (GRID, assert_same, assert_same_moving, counted_extraction, grid_run, write_grid_folder,
                                write_settings)
from test_release_test_run import CORNER, chooses
from test_release_versions import rewrite_info

# rows measured forward only (D192): the stitching in measurement order places one row and warns, as known
pytestmark = pytest.mark.filterwarnings("ignore:SEM, measurement order stitching incomplete:UserWarning")

RANSAC = replace(SHORT, calibration=RANSAC_AFFINE)
# The measured field's affine error: x scale +80 ppm, y scale -40 ppm, a rotation and a skew (contour CSVs, mask nm)
A = np.array([[80e-6, -30e-6], [50e-6, -40e-6]])
DEFECT = np.array([4000.0, -2600.0])  # the contacts within 200 nm of here measured 25 nm off in x, as mask defects


def affine_and_defects(k, local, mask):
    """Every image sees the same error at the same place on the mask, so the stitching leaves it in."""
    error = mask @ A.T
    error[defects(mask), 0] += 25.0
    return error


def defects(design_nm):
    return np.linalg.norm(design_nm - DEFECT, axis=1) < 200


def ransac_run(folder):
    """The rows raster of 3 rows of 4 images (the inner ones with 8 neighbours) with A and the defects, calibrated by
    the RANSAC affine; and its log."""
    lines = []
    return analysed_scan(folder, row_steps(3, 4), RANSAC, sem_error=affine_and_defects, lines=lines), lines


def test_the_ransac_affine_recovers_the_fields_affine_and_every_contact_keeps_its_error(tmp_path):
    """One affine for the whole run, fitted on the stitched contacts as they are: the field's affine recovered, the
    defects not inliers and still with their 25 nm; exactly what the research pipeline's ransac_affine gives (τ 0.5 nm,
    seed 0), so seeded: again the same to the last bit, whatever τ and seed the run's settings hold."""
    r, lines = ransac_run(tmp_path)
    m, bad = r.moving, defects(r.design_nm)
    assert m.models.shape == (1, 3, 3) and m.inliers.shape == (len(r.design_nm),) and 3 <= bad.sum() < 20
    # within 5 ppm of terms of 30 to 80 ppm: the stitching of the 0.1 nm noisy contacts leaves a few ppm (3 ppm here)
    np.testing.assert_allclose(m.models[0][:2, :2], np.linalg.inv(np.eye(2) + A), atol=5e-6)
    assert not m.inliers[bad].any() and m.inliers[~bad].mean() > 0.99
    assert np.isfinite(m.residuals).all() and (m.residuals[bad, 0] > 20).all()
    assert (m.window == 0).all() and m.counts.tolist() == [m.inliers.sum()]

    research = ransac_affine(r.sem_nm, r.design_nm, 0.5, seed=0)
    assert_same(m.models[0], research.model)
    assert_same(m.references[0], research.reference)
    assert_same(m.inliers, research.inliers)
    assert_same(m.residuals, research.residuals)
    for settings in (r.settings, replace(r.settings, ransac_threshold_nm=5.0, ransac_seed=7)):  # never read from them
        assert_same_moving(calibrated(replace(r, settings=settings), lambda line: None), m)
    assert RANSAC_THRESHOLD_NM == 0.5

    said, = [line for line in lines if line.startswith("RANSAC affine")]
    assert f"{m.inliers.sum()} of {len(m.inliers)} contacts within 0.5 nm of it" in said and "Tx " in said
    assert f"the other {bad.sum()} are left out of the fit only and keep their errors" in said
    assert "rotation " in said and "° (" in said and not [line for line in lines if line.startswith("!!")]
    # Stitched + affine (D142): every tile by the one affine, which gives each contact its error
    np.testing.assert_array_equal(tile_affines(r), [window_affine(m, 0)] * len(r.centers))
    np.testing.assert_allclose(apply_affine(window_affine(m, 0), r.sem_nm), r.design_nm + m.residuals, atol=1e-6)


def test_the_tabs_the_exports_and_the_review_show_every_contacts_ransac_error(tmp_path):
    """The Registration tab's maps, means and summary, Map data, Stitched + affine and the review take the RANSAC
    residuals of every contact, outliers included."""
    style.setup()
    pg.mkQApp()
    r, _ = ransac_run(tmp_path)
    m, bad = r.moving, defects(r.design_nm)
    view = RegistrationView(r, use_opengl=False)
    view.resize(1400, 900)
    np.testing.assert_array_equal(view.error_nm, m.residuals)  # every stripe ticked: every contact
    expected = row_means(r.design_nm[:, 1], np.column_stack([m.residuals, np.linalg.norm(m.residuals, axis=1)]),
                         r.settings.row_gap_nm)[:2]
    for found, wanted in zip(view.contact_rows, expected):
        np.testing.assert_allclose(found, wanted)
    text = view.summary.text()
    assert "Error = measured (SEM) − design after the RANSAC affine, one for the whole run: " in text
    assert f"RANSAC affine: {m.inliers.sum()} of {len(m.inliers)} contacts within 0.5 nm of it" in text
    assert "window" not in text and "Tx " in text
    view.copy_map_data(",")
    _, *rows = csv.reader(QtWidgets.QApplication.clipboard().text().splitlines())
    np.testing.assert_allclose(np.array(rows, dtype=float)[:, 2:], m.residuals)
    assert (np.array(rows, dtype=float)[bad, 2] > 20).all()
    view.close()

    stitching = StitchingView(r, use_opengl=False)
    stitching.placement.setCurrentIndex(2)  # Stitched + affine
    stitching.boxes["SEM–design pairs"].setChecked(True)
    normal, long = stitching.layers["SEM–design pairs"]
    np.testing.assert_allclose(np.column_stack(normal.getData())[1::6] + stitching.origin, r.design_nm + m.residuals,
                               atol=1e-6)
    shift, affine = stitching.shifts["stitched"][0], window_affine(m, 0)
    expected = np.concatenate([apply_affine(affine, p + shift[k]) for k, p in enumerate(r.sem_points)])
    np.testing.assert_allclose(np.column_stack(stitching.layers["Measured centres"].getData()) + stitching.origin,
                               expected, atol=1e-6)
    stitching.close()

    found = review(r)
    assert found["registration_error_after_ransac_affine_nm"] == {
        name: round(value, 3) + 0.0 for name, value in error_summary(m.residuals).items()}
    assert found["ransac_affine"]["inliers"] == m.inliers.sum() and found["ransac_affine"]["contacts"] == len(m.inliers)
    assert found["ransac_affine"]["threshold_nm"] == 0.5 and "moving_windows" not in found
    assert found["parameters_changed_from_default"]["calibration"] == RANSAC_AFFINE


def test_a_low_inlier_share_is_said_plainly_and_cancel_stops_the_search(monkeypatch):
    """On contacts that are only stitched few may lie within 0.5 nm, which is not an error: MaskReg's calibration gives
    no warning (the research app's ransac_affine still does) and logs the inliers in a plain line. The search reports
    its progress, and a progress report that raises (MaskReg's Cancel) stops it there."""
    rng = np.random.default_rng(2)
    design = np.array([(x, y) for x in np.arange(0, 3000, 100.0) for y in np.arange(0, 3000, 100.0)])
    sem = design + rng.normal(0, 3.0, design.shape)  # 3 nm scatter: about 1 contact in 100 within 0.5 nm
    lines, stages = [], []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = ransac_calibration(sem, design, lines.append, lambda fraction, stage: stages.append((fraction, stage)))
    assert caught == [] and m.inliers.mean() < 0.1
    assert len(lines) == 1 and lines[0].startswith("RANSAC affine (10000 samples drawn): ")
    assert not lines[0].startswith(("!!", "Warning")) and "too tight" not in lines[0]
    assert stages[0] == (1 / 10000, "RANSAC affine: sample 1 of 10000")
    assert [fraction for fraction, _ in stages] == sorted(fraction for fraction, _ in stages)
    with pytest.warns(UserWarning, match="may be too tight"):  # the research app's call, unchanged
        ransac_affine(sem, design, 0.5)

    class Cancelled(Exception):
        pass

    def cancel(fraction, stage):
        raise Cancelled
    drawn, original = [], release_analysis.ransac_affine_steps

    def counted(*args, **kwargs):
        for step in original(*args, **kwargs):
            drawn.append(step.iteration)
            yield step
    monkeypatch.setattr(release_analysis, "ransac_affine_steps", counted)
    with pytest.raises(Cancelled):
        ransac_calibration(sem, design, lines.append, cancel)
    assert drawn == [1]


def test_switching_the_calibration_redoes_only_the_calibration_and_the_run_file_keeps_it(tmp_path, monkeypatch):
    """The calibration is a calibration parameter (D193): the RANSAC affine and back again redo only the calibration and
    give what a full run gives; the run file keeps the setting and the inliers. A run file saved before has neither
    and opens as the moving window."""
    records = write_grid_folder(tmp_path)
    shown = grid_run(tmp_path, records)
    ransac = replace(GRID, calibration=RANSAC_AFFINE)
    full = grid_run(tmp_path, records, ransac)
    assert "calibration" in CALIBRATION and calibration_only(shown, ransac) and calibration_only(full, GRID)
    assert not calibration_only(shown, replace(ransac, stitch_method="image by image"))

    def not_called(*args, **kwargs):
        raise AssertionError("read, stitched or merged again")
    with monkeypatch.context() as patch:
        for name in ("load_image_tiles", "read_contour_folder", "stitch_sem", "stitch_tiles", "stitch_design",
                     "stitch_image_by_image", "merge_observations", "design_errors_after_stitching"):
            patch.setattr(release_analysis, name, not_called)
        lines = []
        redone = recalibrated(shown, ransac, lines.append)
        back = recalibrated(redone, GRID)
    assert lines[0] == "Reused: the extraction and the stitching. Redone: the calibration (calibration moving window → " \
                       "RANSAC affine)"
    assert lines[1].startswith("RANSAC affine (")
    assert_same_moving(redone.moving, full.moving)
    assert redone.settings == full.settings and redone.sem_nm is shown.sem_nm
    assert_same_moving(back.moving, shown.moving)

    save_cache(redone, tmp_path / "user")
    loaded, _ = load_cache(tmp_path, tmp_path / "user")
    assert loaded.settings.calibration == RANSAC_AFFINE
    assert_same_moving(loaded.moving, redone.moving)

    path = save_cache(shown, tmp_path / "user")  # a moving-window run, as saved before the setting existed
    with np.load(path) as arrays:
        content = {name: arrays[name] for name in arrays.files if name != "moving/inliers"}
    with open(path, "wb") as f:
        np.savez_compressed(f, **content)
    settings = asdict(shown.settings)
    del settings["calibration"]
    rewrite_info(path, settings=settings)
    old, _ = load_cache(tmp_path, tmp_path / "user")
    assert old.settings.calibration == "moving window" and old.moving.inliers.size == 0
    assert_same(old.moving.residuals, shown.moving.residuals)
    assert saved_settings({}).calibration == "moving window"


def test_horizontal_ls_keeps_the_moving_window_and_its_choosers_are_disabled(tmp_path):
    """Horizontal L/S is calibrated in y only by the moving window: asked for the RANSAC affine, the run says it is not
    used and records the moving window; a change of the calibration alone is no change it can honour. Neither chooser
    acts on it."""
    tile = line_space_tile(tmp_path)
    asked = replace(LS_SETTINGS, design_tolerance_nm=7, calibration=RANSAC_AFFINE)
    lines = []
    with ThreadPoolExecutor(1) as pool:
        run = release_analysis.analyse_folder(tmp_path, "images", asked, [tile], log=lines.append, pool=pool)
    assert "Horizontal L/S is calibrated by the moving window along y: the RANSAC affine is not used" in lines
    assert run.settings.calibration == "moving window" and run.moving.inliers.size == 0
    assert not calibration_only(run, asked)
    step_changed = replace(asked, moving_step_um=0.12)
    assert calibration_only(run, step_changed)
    redone = recalibrated(run, step_changed, lambda line: None)
    assert redone.settings.calibration == "moving window" and redone.moving.inliers.size == 0

    style.setup()
    pg.mkQApp()
    chosen = []
    view = RegistrationView(run, use_opengl=False, on_calibration=chosen.append)
    assert view.calibration.currentText() == "Moving window" and not view.calibration.isEnabled()
    assert "y" in view.calibration.toolTip()
    stitching = StitchingView(run, use_opengl=False, on_method=lambda *choice: chosen.append(choice))
    assert stitching.method.currentText() == "all overlaps" and not stitching.method.isEnabled()
    stitching.update_state(busy=False)  # between jobs too
    assert not stitching.method.isEnabled() and not view.calibration.isEnabled()
    for widget in (view, stitching):
        widget.close()
    assert chosen == []


def test_the_method_chooser_offers_pattern_contours_its_own_two_ways(tmp_path):
    """Pattern contours stitches the images by their contours (D156): all at once, or one after the other (D220)."""
    records = write_grid_folder(tmp_path, 2, 2)
    try:  # calibrated if its contacts were measured against the design as patterns (D209), else stopped
        result = grid_run(tmp_path, records, replace(GRID, pattern="contours"))
    except AnalysisFailed as stopped:
        result = stopped.result
    style.setup()
    pg.mkQApp()
    chosen = []
    view = StitchingView(result, use_opengl=False, on_method=lambda *choice: chosen.append(choice))
    assert view.method.isEnabled() and view.method.currentText() == "all at once"
    assert [view.method.itemText(k) for k in range(view.method.count())] == ["all at once", "one image after the other"]
    view.method.setCurrentText("one image after the other")
    assert chosen == [("contour_stitching", "one image after the other")]
    view.update_state(busy=True)
    assert not view.method.isEnabled()
    view.update_state(busy=False)  # a choice whose run was cancelled goes back to the run's
    assert view.method.currentText() == "all at once" and len(chosen) == 1
    view.close()


def log_of(window) -> str:
    return window.log_view.toPlainText()


def row_of(view, widget):
    """The row of controls (a layout in the view's layout) that holds the widget."""
    rows = [view.layout().itemAt(k).layout() for k in range(view.layout().count())]
    return next(row for row in rows if row is not None and row.indexOf(widget) >= 0)


def test_the_choosers_restart_from_the_stitching_or_redo_the_calibration_and_keep_the_parameter(tmp_path, monkeypatch):
    """In the window, on 3 rows of 3 images (the middle one with 8 neighbours): each chooser shows the run's choice in
    its tab's row of controls. Another Method restarts from the stitching (every image read from the store) and the
    RANSAC affine redoes only the calibration, at once, without a question; both are kept as the current parameters
    (the Parameters window shows them); both choosers are disabled while a job runs; a choice whose run is cancelled
    goes back to the run's."""
    data = tmp_path / "data"
    records = write_grid_folder(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *args: asked.append(args) or None)
    window = make_window(tmp_path)
    write_settings(window)
    pool = ThreadPoolExecutor(2)  # the extractions in this process, to count them
    monkeypatch.setattr(window, "kept_helpers", lambda: pool)
    window.resize(1600, 1000)
    window.show()
    window.open_folder(str(data))
    wait(window)
    stitching, registration = window.stitching_view, window.registration_view
    assert stitching.method.currentText() == "all overlaps" and stitching.method.isEnabled()
    assert not stitching.method.isHidden() and row_of(stitching, stitching.method).indexOf(stitching.placement) >= 0
    assert registration.calibration.currentText() == "Moving window" and registration.calibration.isEnabled()
    assert row_of(registration, registration.calibration).indexOf(registration.values) >= 0
    assert [registration.calibration.itemText(k) for k in range(2)] == ["Moving window", "RANSAC affine"]

    extracted = counted_extraction(monkeypatch)
    stitching.method.setCurrentText("image by image")
    assert window.busy and not window.stitching_view.method.isEnabled()
    assert not window.registration_view.calibration.isEnabled()
    wait(window)
    assert "Images: 9 read from the store, 0 extracted" in log_of(window) and extracted == []
    assert "Stitching method: image by image" in log_of(window)
    assert window.result.settings.stitch_method == window.settings().stitch_method == "image by image"
    assert window.stitching_view.method.currentText() == "image by image" and window.stitching_view.method.isEnabled()
    dialog = ParametersDialog(window.settings(), PARAMETERS["images"], window.preferences)  # as Analysis > Parameters
    assert dialog.editors["stitch_method"].currentText() == "image by image"
    by_image = window.result

    read = log_of(window).count("Images: ")
    window.registration_view.calibration.setCurrentText("RANSAC affine")
    wait(window)
    text = log_of(window)
    assert "=== Redoing the calibration of" in text and text.count("Images: ") == read
    assert "Redone: the calibration (calibration moving window → RANSAC affine)" in text
    assert "Warning: RANSAC" not in text and asked == []
    r = window.result
    assert r.settings.calibration == window.settings().calibration == RANSAC_AFFINE
    assert r.sem_nm is by_image.sem_nm and len(r.moving.inliers) == len(r.design_nm)
    view = window.registration_view
    assert view.calibration.currentText() == "RANSAC affine" and "after the RANSAC affine" in view.summary.text()
    np.testing.assert_array_equal(view.error_nm, r.moving.residuals)
    assert load_cache(data, tmp_path / "user cache")[0].settings.calibration == RANSAC_AFFINE
    window.stitching_view.placement.setCurrentIndex(2)  # Stitched + affine, with the RANSAC affine
    dialog = ParametersDialog(window.settings(), PARAMETERS["images"], window.preferences)
    assert dialog.editors["calibration"].currentText() == RANSAC_AFFINE

    window.registration_view.calibration.setCurrentText("Moving window")
    wait(window)
    assert_same_moving(window.result.moving, by_image.moving)

    with monkeypatch.context() as patch:  # a choice whose run is cancelled: the chooser shows the run's again
        patch.setattr(window.job, "start", lambda work: window.job.cancelled.emit())
        window.stitching_view.method.setCurrentText("fingerprint")
    assert window.stitching_view.method.currentText() == "image by image" and window.stitching_view.method.isEnabled()
    assert window.result.settings.stitch_method == "image by image"
    pool.shutdown()
    window.close()


def test_the_choosers_act_on_a_test_run_and_save_nothing(tmp_path, monkeypatch):
    data = tmp_path / "data"
    records = write_grid_folder(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *args: str(data))
    chosen = [str(records[k].image_path) for k in CORNER]
    monkeypatch.setattr(release_app, "PartDialog", chooses(chosen))
    window = make_window(tmp_path)
    write_settings(window)
    pool = ThreadPoolExecutor(2)
    monkeypatch.setattr(window, "kept_helpers", lambda: pool)
    window.actions["test_run"].trigger()
    wait(window)
    assert window.result.part_of == 9

    window.stitching_view.method.setCurrentText("image by image")
    wait(window)
    assert window.result.part_of == 9 and window.result.image_paths == chosen
    assert window.result.settings.stitch_method == "image by image"
    assert "Images: 4 read from the store, 0 extracted" in log_of(window)
    window.registration_view.calibration.setCurrentText("RANSAC affine")
    wait(window)
    assert "Redone: the calibration (calibration moving window → RANSAC affine)" in log_of(window)
    assert window.result.part_of == 9 and window.result.settings.calibration == RANSAC_AFFINE
    assert [path for path in cache_paths(data, tmp_path / "user cache") if path.exists()] == []
    assert "Test run: 4 of 9 images" in window.windowTitle()
    pool.shutdown()
    window.close()


def test_the_method_chooser_restarts_a_run_that_stopped_after_the_stitching(tmp_path, monkeypatch):
    """A run that measured too few contacts shows its Stitching tab alone (D102): there another method is what a user
    wants most, so the Method chooser restarts it (from the store) as on a complete run."""
    data = tmp_path / "data"
    data.mkdir()
    records = write_folder_measuring_nothing(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args: None)
    window = make_window(tmp_path)
    window.preferences.setValue("settings", '{"layer": 1, "datatype": 0, "detection": "otsu"}')
    pool = ThreadPoolExecutor(2)
    monkeypatch.setattr(window, "kept_helpers", lambda: pool)
    window.open_folder(str(data))
    wait(window)
    assert window.failure is not None and window.centralWidget().count() == 1
    assert window.stitching_view.method.isEnabled() and window.stitching_view.method.currentText() == "all overlaps"

    window.stitching_view.method.setCurrentText("image by image")
    wait(window)
    assert window.failure is not None and "Images: 4 read from the store, 0 extracted" in log_of(window)
    assert window.result.settings.stitch_method == window.settings().stitch_method == "image by image"
    assert window.stitching_view.method.currentText() == "image by image"
    assert not (data / CACHE_NAME).exists()
    pool.shutdown()
    window.close()


def test_the_parameters_window_shows_the_calibration_and_the_sets_keep_it(tmp_path, monkeypatch):
    """The calibration is a parameter of both kinds of folder in the Registration section, saved and loaded with a set;
    a set saved before it existed gives the moving window. The RANSAC threshold is none: neither the window nor a set
    can change it."""
    pg.mkQApp()
    assert all("calibration" in PARAMETERS[kind] for kind in PARAMETERS)
    assert "calibration" in dict((title, names) for title, names, _ in SECTIONS)["Registration"]
    assert "ransac_threshold_nm" not in USER_PARAMETERS and DEFAULTS.calibration == "moving window"
    saved_in = QtCore.QSettings(str(tmp_path / "preferences.ini"), QtCore.QSettings.Format.IniFormat)
    dialog = ParametersDialog(replace(DEFAULTS, calibration=RANSAC_AFFINE), PARAMETERS["contour CSV"], saved_in)
    editor = dialog.editors["calibration"]
    assert [editor.itemText(k) for k in range(editor.count())] == list(CALIBRATIONS)
    assert editor.currentText() == RANSAC_AFFINE and "ransac_threshold_nm" not in dialog.editors
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *args, **kwargs: ("RANSAC set", True))
    dialog.save_button.click()
    assert read_sets(saved_in)["RANSAC set"]["calibration"] == RANSAC_AFFINE

    saved_in.setValue("parameter_sets", json.dumps({"old": {"max_match_nm": 30.0, "ransac_threshold_nm": 2.0},
                                                    "RANSAC set": read_sets(saved_in)["RANSAC set"]}))
    other = ParametersDialog(DEFAULTS, PARAMETERS["images"], saved_in)
    other.saved.setCurrentText("RANSAC set")
    other.load_button.click()
    assert other.values().calibration == RANSAC_AFFINE
    other.saved.setCurrentText("old")
    other.load_button.click()
    assert other.values() == replace(DEFAULTS, max_match_nm=30.0)  # the moving window; the threshold untouched
    assert other.values().ransac_threshold_nm == 0.5
