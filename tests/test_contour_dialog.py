"""The release's contour diagnosis window (release/contour_dialog.py, docs/SPEC.md D129), without a display."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

import time
import threading
from dataclasses import replace

import cv2
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtTest

from affine_ransac.analysis import CONTOUR_SETTINGS, any_shape_options, contour_options, line_options
from affine_ransac.features.contact import contact_mask
from affine_ransac.features.lines import column_noise_px, roughness_px
from affine_ransac.io.sem_image import load_sem_image
from affine_ransac.pipeline import find_contacts, find_contours, find_lines, prepared_image
from affine_ransac.release import style
from affine_ransac.release.analysis import DEFAULTS
from affine_ransac.release.contour_dialog import GROUPS, ContourDialog, drawable_contours, drawable_edges
from affine_ransac.release.contour_dialog import PreparedImageCache, diagnose
from affine_ransac.step_log import StepLog
from test_contours import shape_image, vertical_lines
from test_lines import line_image
from test_pipeline import FOV, LATTICE, SIZE, render_tile
from test_release import make_window

SETTINGS = replace(DEFAULTS, detection="otsu",  # the synthetic tiles are found with otsu (test_release_versions)
                   max_edge_noise_px=0.0)  # on by default (D212): the tests of the noisy edges set it


def open_dialog(tmp_path, settings=SETTINGS, image=None, *, automatic=True):
    """The window with a synthetic tile (or this image) loaded; and the tile's path."""
    style.setup()
    pg.mkQApp()
    path = tmp_path / "tile.png"
    image = render_tile(LATTICE, (0.0, 0.0), FOV, SIZE, seed=1) if image is None else image
    cv2.imencode(".png", image)[1].tofile(str(path))
    dialog = ContourDialog(settings, str(tmp_path))
    if automatic:
        dialog.auto_box.setChecked(True)
    dialog.load_image(str(path))
    settle(dialog)
    return dialog, path


def settle(dialog, seconds=30):
    """Wait until the window has shown the contacts of the settings in it."""
    end = time.time() + seconds
    while (dialog.running or dialog.timer.isActive()) and time.time() < end:
        pg.mkQApp().processEvents()
        time.sleep(0.01)
    assert not dialog.running and not dialog.timer.isActive(), "the search did not finish"


def test_the_window_edits_every_contour_setting_in_its_groups():
    edited = tuple(name for _, names in GROUPS for name in names)
    release_only = ("inner_contours", "inner_from_design", "edges_before_denoise", "max_edge_noise_px",
                    "smooth_window", "canny_high", "canny_low_ratio", "min_length_px")  # D199-D202, D204-D206
    assert tuple(name for name in edited if name not in release_only) == ("pattern",) + CONTOUR_SETTINGS
    assert set(release_only[:2]) <= set(dict(GROUPS)["Detection (thresholding)"])
    assert dict(GROUPS)["Edge refinement"][-2:] == ("max_edge_noise_px", "smooth_window")  # after the refinement


def test_the_settings_scroll_so_the_window_fits_a_screen_shorter_than_them():
    """D211: the settings column scrolls; the window's smallest height does not grow with the settings."""
    style.setup()
    pg.mkQApp()
    dialog = ContourDialog(SETTINGS)
    column = dialog.settings_area.widget()
    assert column.layout().itemAt(column.layout().count() - 2).widget().title() == "Edge refinement"
    assert dialog.minimumSizeHint().height() < column.minimumSizeHint().height() / 2
    dialog.close()


def test_the_window_shows_the_contacts_a_run_finds(tmp_path):
    dialog, path = open_dialog(tmp_path)
    image = load_sem_image(path)
    detected, refined, _ = find_contacts(image, **contour_options(SETTINGS))

    for name, contacts in (("Detected centres", detected), ("Refined centres", refined)):
        x, y = dialog.layers[name].getData()
        np.testing.assert_array_equal(np.column_stack([x, y]), contacts.centers)
    np.testing.assert_array_equal(dialog.layers["Threshold mask"].image, contact_mask(image, method="otsu")[0])
    assert dialog.summary.text().startswith(f"<b>{len(refined.centers)} contacts found</b> (otsu, threshold at grey "
                                            f"level {detected.threshold:.0f})")
    assert "touching the image border" in dialog.summary.text()  # the contacts cut by the image's edges
    # the mask covers the image: off at start; the contours and centres on (D76, D113)
    assert [name for name, box in dialog.boxes.items() if box.isChecked()] == \
        ["Detected contours", "Detected centres", "Refined contours", "Refined centres"]
    assert not dialog.layers["Threshold mask"].isVisible() and dialog.layers["Refined contours"].isVisible()


def test_contours_require_a_click_until_automatic_retrieval_is_enabled(tmp_path):
    dialog, path = open_dialog(tmp_path, automatic=False)
    assert not dialog.auto_box.isChecked()
    assert dialog.search_button.isEnabled()
    assert not dialog.log_box.toPlainText()
    assert not dialog.layers["Refined contours"].isVisible()

    dialog.search_button.click()
    settle(dialog)
    assert dialog.layers["Refined contours"].isVisible()
    assert "contacts found" in dialog.summary.text()
    first = dialog.log_box.toPlainText()

    dialog.editors["max_area_px"].setValue(1)
    settle(dialog)
    assert "Get contours" in dialog.summary.text()
    assert not dialog.layers["Refined contours"].isVisible()
    assert dialog.log_box.toPlainText() == first

    dialog.auto_box.setChecked(True)
    settle(dialog)
    assert "0 contacts found" in dialog.summary.text()
    second = dialog.log_box.toPlainText()
    assert second != first

    dialog.auto_box.setChecked(False)
    dialog.load_image(str(path))
    settle(dialog)
    assert dialog.log_box.toPlainText() == second
    assert not dialog.layers["Refined contours"].isVisible()


def test_a_change_finds_the_contacts_again_with_the_newest_settings(tmp_path):
    dialog, _ = open_dialog(tmp_path)
    dialog.editors["max_area_px"].setValue(1)
    settle(dialog)
    assert dialog.summary.text().startswith("<b>0 contacts found</b>") and "larger than 1 px" in dialog.summary.text()

    # changes made while a search runs: only the newest settings are shown
    dialog.editors["max_area_px"].setValue(0)
    dialog.search()
    dialog.editors["min_area_px"].setValue(10 ** 6)
    dialog.search()
    settle(dialog)
    assert dialog.summary.text().startswith("<b>0 contacts found</b>") and "smaller than 1000000 px" in \
        dialog.summary.text()


def test_downstream_changes_reuse_preprocessing_with_identical_contours(monkeypatch):
    from affine_ransac.release import contour_dialog
    image = shape_image(vertical_lines, noise=5.0)
    s = replace(SETTINGS, pattern="contours", dark_contacts=False, denoise="total variation")
    calls = []
    prepare = contour_dialog.prepared_image

    def counted(*args, **kwargs):
        calls.append(1)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(contour_dialog, "prepared_image", counted)
    cache = PreparedImageCache()
    diagnose(image, s, cache)
    changed = replace(s, min_area_px=50, edge_blur_px=0.5, upscale=2, detection="otsu3")
    reused = diagnose(image, changed, cache)
    assert len(calls) == 1
    assert "reuse flattened and denoised image" in reused.log.seconds
    assert "total variation rounds" not in reused.log.counts  # no old work attributed to this search
    fresh = diagnose(image, changed)
    np.testing.assert_array_equal(reused.image, fresh.image)
    np.testing.assert_array_equal(reused.mask, fresh.mask)
    for found, expected in ((reused.detected, fresh.detected), (reused.refined, fresh.refined)):
        np.testing.assert_array_equal(drawable_contours(found), drawable_contours(expected))
        np.testing.assert_array_equal(found.region, expected.region)
        np.testing.assert_array_equal(found.closed, expected.closed)
        assert found.threshold == expected.threshold and found.left_out == expected.left_out


def test_preprocessing_cache_invalidates_for_each_active_option_and_new_image(monkeypatch):
    from affine_ransac.release import contour_dialog
    calls = []

    def prepare(image, *args, **kwargs):
        calls.append(args)
        return image.copy()

    monkeypatch.setattr(contour_dialog, "prepared_image", prepare)
    cache, image = PreparedImageCache(), np.zeros((8, 9), np.uint8)
    s = SETTINGS
    for changes in ({}, {"background_px": 10}, {"dark_contacts": False}, {"denoise": "median"},
                    {"median_px": 5}, {"denoise": "non-local means"}, {"nlm_h": 12},
                    {"denoise": "total variation"}, {"tv_weight": 0.2}):
        s = replace(s, **changes)
        previous = len(calls)
        cache.prepare(image, s, StepLog())
        assert len(calls) == previous + 1
        cache.prepare(image, replace(s, pattern="lines", min_area_px=30), StepLog())
        assert len(calls) == previous + 1
    cache.prepare(image, replace(s, median_px=7, nlm_h=20), StepLog())  # inactive options
    assert len(calls) == 9
    cache.prepare(image.copy(), s, StepLog())  # even a same-sized reload must not reuse the old image
    assert len(calls) == 10


def test_new_image_during_search_does_not_reuse_old_preparation(tmp_path, monkeypatch):
    from affine_ransac.release import contour_dialog
    prepare = contour_dialog.prepared_image
    entered, finish = threading.Event(), threading.Event()

    def waiting(*args, **kwargs):
        entered.set()
        assert finish.wait(10), "test did not release the preprocessing worker"
        return prepare(*args, **kwargs)

    monkeypatch.setattr(contour_dialog, "prepared_image", waiting)
    style.setup()
    pg.mkQApp()
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    cv2.imencode(".png", np.full((80, 90), 70, np.uint8))[1].tofile(str(first))
    cv2.imencode(".png", np.full((80, 90), 140, np.uint8))[1].tofile(str(second))
    dialog = ContourDialog(SETTINGS)
    try:
        dialog.load_image(str(first))
        dialog.search_button.click()
        assert entered.wait(10)
        old_cache = dialog.preparation
        dialog.load_image(str(second))
        assert dialog.preparation is not old_cache
        finish.set()
        settle(dialog)
        assert not dialog.log_box.toPlainText()  # the old search must not start another in manual mode
        assert not dialog.layers["Refined contours"].isVisible()
        np.testing.assert_array_equal(dialog.prepared, np.full((80, 90), 140, np.uint8))
        assert dialog.preparation.image is dialog.image
        # A later downstream change should reuse the second image, with no further preparation.
        def unexpected(*args, **kwargs):
            raise AssertionError("preprocessing ran again")
        monkeypatch.setattr(contour_dialog, "prepared_image", unexpected)
        dialog.editors["min_area_px"].setValue(50)
        dialog.search_button.click()
        settle(dialog)
        assert "contacts found" in dialog.summary.text()
        assert "reuse flattened and denoised image" in dialog.log_box.toPlainText().strip().split("\n\n")[-1]
    finally:
        finish.set()
        dialog.close()


def test_invalid_settings_are_named_and_cannot_be_applied(tmp_path):
    dialog, _ = open_dialog(tmp_path)
    dialog.editors["normal_span"].setValue(0)
    settle(dialog)
    assert "normal_span must be &gt;= 1" in dialog.summary.text()
    assert not dialog.apply_button.isEnabled()
    dialog.editors["normal_span"].setValue(3)
    settle(dialog)
    assert dialog.apply_button.isEnabled() and "contacts found" in dialog.summary.text()


def test_settings_that_change_nothing_are_greyed_out(tmp_path):
    dialog, _ = open_dialog(tmp_path)
    assert not dialog.editors["min_solidity"].isEnabled()  # band only
    dialog.editors["detection"].setCurrentText("band")
    assert dialog.editors["min_solidity"].isEnabled()
    dialog.editors["refinement"].setCurrentText("none")
    assert [name for name, widget in dialog.editors.items() if not widget.isEnabled()] == \
        ["median_px", "nlm_h", "tv_weight", "clahe_clip", "clahe_tiles", "canny_high", "canny_low_ratio",
         "min_length_px", "inner_contours", "inner_from_design", "search_px", "edge_step_px", "edge_blur_px", "normal_span", "edges_before_denoise", "max_edge_noise_px",
         "smooth_window"]
    for method, option in (("median", "median_px"), ("non-local means", "nlm_h"), ("total variation", "tv_weight")):
        dialog.editors["denoise"].setCurrentText(method)  # each method's option only
        assert [name for name in ("median_px", "nlm_h", "tv_weight") if dialog.editors[name].isEnabled()] == [option]
    for method, enabled in (("global", False), ("adaptive", True), ("none", False)):  # CLAHE's options: adaptive only
        dialog.editors["equalize"].setCurrentText(method)
        assert [dialog.editors[name].isEnabled() for name in ("clahe_clip", "clahe_tiles")] == [enabled, enabled]
    assert not dialog.boxes["Refined contours"].isEnabled() and not dialog.layers["Refined contours"].isVisible()


def test_gaussian_smoothing_updates_the_preview_without_retrieving_contours(tmp_path):
    dialog, path = open_dialog(tmp_path, replace(SETTINGS, detection_blur_px=0), automatic=False)
    image = load_sem_image(path)
    np.testing.assert_array_equal(dialog.image_item.image, image)

    dialog.editors["detection_blur_px"].setValue(3.0)
    settle(dialog)
    smoothed = cv2.GaussianBlur(image, (0, 0), sigmaX=3.0)
    np.testing.assert_array_equal(dialog.image_item.image, smoothed)
    assert not dialog.log_box.toPlainText()

    dialog.search_button.click()
    settle(dialog)
    np.testing.assert_array_equal(dialog.image_item.image, smoothed)
    _, mask = cv2.threshold(smoothed, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    np.testing.assert_array_equal(dialog.layers["Threshold mask"].image, mask)

    searches = dialog.log_box.toPlainText()
    dialog.editors["detection_blur_px"].setValue(0)
    settle(dialog)
    np.testing.assert_array_equal(dialog.image_item.image, image)
    assert dialog.log_box.toPlainText() == searches


def test_with_equalization_the_mask_and_the_line_are_those_of_the_equalized_threshold(tmp_path):
    """D167: the threshold mask is that of the run's equalized threshold, the contacts those a run finds, and the line
    names the equalization; adaptive with the threshold edge rule is refused, in red."""
    dialog, path = open_dialog(tmp_path, automatic=False)
    image = load_sem_image(path)
    blurred = cv2.GaussianBlur(prepared_image(image, upscale=2), (0, 0), sigmaX=3.0)
    dialog.editors["upscale"].setValue(2)
    dialog.editors["clahe_tiles"].setValue(4)
    past_searches = ""
    for method, expected, words in (
        ("global", cv2.equalizeHist(blurred), "otsu on the equalized histogram, threshold at grey level"),
        ("adaptive", cv2.createCLAHE(2.0, (4, 4)).apply(blurred),
         "otsu after adaptive equalization, threshold at grey level"),
    ):
        dialog.editors["equalize"].setCurrentText(method)
        settle(dialog)
        assert dialog.log_box.toPlainText() == past_searches
        np.testing.assert_array_equal(dialog.image_item.image, expected)

        dialog.search_button.click()
        settle(dialog)
        np.testing.assert_array_equal(dialog.image_item.image, expected)
        s = replace(SETTINGS, equalize=method, clahe_tiles=4, upscale=2)
        assert dialog.values() == s
        mask, threshold = contact_mask(prepared_image(image, upscale=2), blur_sigma=3.0, method="otsu",
                                       equalize=method, clahe_tiles=4)
        np.testing.assert_array_equal(dialog.layers["Threshold mask"].image, mask)
        x, y = dialog.layers["Refined centres"].getData()
        np.testing.assert_array_equal(np.column_stack([x, y]), find_contacts(image, **contour_options(s))[1].centers)
        assert f"({words} {threshold:.0f}" in dialog.summary.text()
        frame = "before equalization" if method == "global" else "of the equalized image"
        assert frame in dialog.summary.text()
        past_searches = dialog.log_box.toPlainText()

    dialog.original_box.setChecked(True)
    np.testing.assert_array_equal(dialog.image_item.image, image)
    dialog.original_box.setChecked(False)
    np.testing.assert_array_equal(dialog.image_item.image, expected)

    dialog.editors["refinement"].setCurrentText("threshold")
    settle(dialog)
    assert "adaptive cannot go with refinement threshold" in dialog.summary.text()
    assert not dialog.apply_button.isEnabled()
    assert not dialog.search_button.isEnabled()

    dialog.editors["equalize"].setCurrentText("none")
    settle(dialog)
    np.testing.assert_array_equal(dialog.image_item.image, blurred)
    assert dialog.log_box.toPlainText() == past_searches


def test_with_the_background_flattened_the_window_shows_the_image_the_contacts_are_found_in(tmp_path):
    """D130: the preview and threshold mask use the flattened image; the threshold edge rule is a choice."""
    dialog, path = open_dialog(tmp_path)
    image = load_sem_image(path)
    np.testing.assert_array_equal(dialog.image_item.image, cv2.GaussianBlur(image, (0, 0), sigmaX=1.5))

    dialog.editors["background_px"].setValue(40)
    dialog.editors["refinement"].setCurrentText("threshold")
    settle(dialog)
    flattened = prepared_image(image, 40.0)
    s = replace(SETTINGS, background_px=40.0, refinement="threshold")
    np.testing.assert_array_equal(dialog.image_item.image, cv2.GaussianBlur(flattened, (0, 0), sigmaX=1.5))
    np.testing.assert_array_equal(dialog.layers["Threshold mask"].image, contact_mask(flattened, method="otsu")[0])
    x, y = dialog.layers["Refined centres"].getData()
    np.testing.assert_array_equal(np.column_stack([x, y]), find_contacts(image, **contour_options(s))[1].centers)
    assert "of the image flattened" in dialog.summary.text() and dialog.values() == s


def test_upscaled_the_window_shows_the_upscaled_image_over_the_image_as_loaded(tmp_path):
    """D131: the image the contacts are found in has more pixels, covering the same area: the axes stay pixels of the
    image as loaded, as do the contours; the threshold mask is that of the upscaled image."""
    dialog, path = open_dialog(tmp_path)
    image = load_sem_image(path)
    dialog.editors["upscale"].setValue(2)
    settle(dialog)
    s = replace(SETTINGS, upscale=2)
    big = prepared_image(image, upscale=2)
    np.testing.assert_array_equal(dialog.image_item.image, cv2.GaussianBlur(big, (0, 0), sigmaX=3.0))
    np.testing.assert_array_equal(dialog.layers["Threshold mask"].image, contact_mask(big, method="otsu",
                                                                                       blur_sigma=1.5 * 2)[0])
    covered = QtCore.QRectF(-0.5, -0.5, image.shape[1], image.shape[0])
    for item in (dialog.image_item, dialog.layers["Threshold mask"]):
        assert item.mapRectToParent(item.boundingRect()) == covered
    x, y = dialog.layers["Refined centres"].getData()
    np.testing.assert_array_equal(np.column_stack([x, y]), find_contacts(image, **contour_options(s))[1].centers)
    assert "of the image upscaled 2×" in dialog.summary.text() and dialog.values() == s


def test_denoised_the_window_shows_the_image_denoised_then_upscaled(tmp_path):
    """D132: the image shown is the one the contacts are found in, denoised before it is upscaled; the line says so."""
    dialog, path = open_dialog(tmp_path)
    image = load_sem_image(path)
    dialog.editors["denoise"].setCurrentText("median")
    dialog.editors["median_px"].setValue(5)
    dialog.editors["upscale"].setValue(2)
    settle(dialog)
    s = replace(SETTINGS, denoise="median", median_px=5, upscale=2)
    denoised = prepared_image(image, denoise="median", median_px=5, upscale=2)
    np.testing.assert_array_equal(dialog.image_item.image, cv2.GaussianBlur(denoised, (0, 0), sigmaX=3.0))
    x, y = dialog.layers["Refined centres"].getData()
    np.testing.assert_array_equal(np.column_stack([x, y]), find_contacts(image, **contour_options(s))[1].centers)
    assert "of the image denoised (median) and upscaled 2×" in dialog.summary.text() and dialog.values() == s


def test_original_image_shows_the_image_as_loaded_in_place_of_the_one_searched(tmp_path):
    """D160: Original image (off at start) shows the image as loaded instead of the denoised and upscaled one, over
    the same area; a new search keeps it; the grey level under the cursor is of the image shown."""
    dialog, path = open_dialog(tmp_path)
    image = load_sem_image(path)
    assert not dialog.original_box.isChecked()
    dialog.editors["denoise"].setCurrentText("median")
    dialog.editors["upscale"].setValue(2)
    settle(dialog)
    searched = cv2.GaussianBlur(prepared_image(image, denoise="median", upscale=2), (0, 0), sigmaX=3.0)
    np.testing.assert_array_equal(dialog.image_item.image, searched)

    dialog.original_box.setChecked(True)
    np.testing.assert_array_equal(dialog.image_item.image, image)
    covered = QtCore.QRectF(-0.5, -0.5, image.shape[1], image.shape[0])
    assert dialog.image_item.mapRectToParent(dialog.image_item.boundingRect()) == covered
    dialog._show_cursor(dialog.plot.vb.mapViewToScene(QtCore.QPointF(10.2, 20.2)))
    assert dialog.cursor_label.text().endswith(f"grey level {image[20, 10]}")
    dialog.editors["min_area_px"].setValue(30)
    settle(dialog)
    np.testing.assert_array_equal(dialog.image_item.image, image)

    dialog.original_box.setChecked(False)
    np.testing.assert_array_equal(dialog.image_item.image, searched)
    dialog._show_cursor(dialog.plot.vb.mapViewToScene(QtCore.QPointF(10.2, 20.2)))
    assert dialog.cursor_label.text().endswith(f"grey level {searched[41, 21]}")  # its own, smaller pixel


def test_with_pattern_lines_the_window_shows_the_edges_of_the_lines(tmp_path):
    """D153: the edges find_lines finds, drawn by the contour layers; the line gives the lines, their roughness and
    noise per column; the centres and the settings lines do not use are greyed out."""
    s = replace(SETTINGS, pattern="lines", dark_contacts=False)  # bright lines
    dialog, path = open_dialog(tmp_path, s, line_image(noise=5.0))
    detected, refined = find_lines(load_sem_image(path), **line_options(s))
    for name, lines in (("Detected contours", detected), ("Refined contours", refined)):
        x, y = dialog.layers[name].getData()
        np.testing.assert_array_equal(np.column_stack([x, y]), drawable_edges(lines))
    text = dialog.summary.text()
    assert text.startswith(f"<b>3 lines found</b> (3 upper and 3 lower edges; otsu, threshold at grey level "
                           f"{detected.threshold:.0f}). ")
    numbers = f"Edge roughness {roughness_px(refined):.2f} px rms, noise per column {column_noise_px(refined):.2f} px."
    assert numbers in text and "left out" not in text
    assert dialog.boxes["Refined contours"].text() == "Refined edges" and dialog.layers["Refined contours"].isVisible()
    assert not dialog.boxes["Refined centres"].isEnabled() and not dialog.layers["Refined centres"].isVisible()
    greyed = [name for name, widget in dialog.editors.items() if not widget.isEnabled()]
    assert greyed == ["median_px", "nlm_h", "tv_weight", "clahe_clip", "clahe_tiles", "min_area_px", "max_area_px",
                      "min_solidity", "min_contrast", "canny_high", "canny_low_ratio", "min_length_px",
                      "inner_contours", "inner_from_design", "normal_span", "edges_before_denoise",
                      "max_edge_noise_px", "smooth_window"]
    assert dialog.values() == s

    dialog.editors["pattern"].setCurrentText("contacts")  # back: contours and centres again
    settle(dialog)
    assert dialog.boxes["Refined contours"].text() == "Refined contours" and dialog.boxes["Refined centres"].isEnabled()
    assert "contacts found" in dialog.summary.text()


def test_with_pattern_contours_the_window_shows_the_contours_of_any_pattern(tmp_path):
    """D155: the contours find_contours finds, drawn by the contour layers, open ones not closed; the line says how
    many are closed and open; the centres and the settings contours do not use are greyed out."""
    def pattern(x, y):  # two lines out of the image and a disc inside it
        return vertical_lines(x, y) | (np.hypot(x - 130, y - 100) < 15)
    s = replace(SETTINGS, pattern="contours", dark_contacts=False)  # bright regions
    dialog, path = open_dialog(tmp_path, s, shape_image(pattern, noise=5.0))
    detected, refined = find_contours(load_sem_image(path), **any_shape_options(s))
    for name, contours in (("Detected contours", detected), ("Refined contours", refined)):
        x, y = dialog.layers[name].getData()
        np.testing.assert_array_equal(np.column_stack([x, y]), drawable_contours(contours))
    drawn = drawable_contours(refined)
    assert len(drawn) == sum(len(points) + 1 for points in refined.points) + 1  # only the disc's is closed
    assert dialog.summary.text() == (f"<b>5 contours found</b>: 1 closed, 4 open, ending at the image border (otsu, "
                                     f"threshold at grey level {detected.threshold:.0f}). ")
    assert dialog.boxes["Refined contours"].text() == "Refined contours" and dialog.layers["Refined contours"].isVisible()
    assert not dialog.boxes["Refined centres"].isEnabled() and not dialog.layers["Refined centres"].isVisible()
    greyed = [name for name, widget in dialog.editors.items() if not widget.isEnabled()]
    assert greyed == ["median_px", "nlm_h", "tv_weight", "clahe_clip", "clahe_tiles", "min_solidity", "min_contrast",
                      "canny_high", "canny_low_ratio", "min_length_px",  # detection canny only (D206)
                      "inner_from_design",  # band only (D199); inner contours with any detection (D201)
                      "edges_before_denoise"]  # with denoising only (D205)
    assert dialog.values() == s

    dialog.editors["equalize"].setCurrentText("adaptive")  # D167: the contours a run finds with it
    settle(dialog)
    detected, refined = find_contours(load_sem_image(path), **any_shape_options(replace(s, equalize="adaptive")))
    x, y = dialog.layers["Refined contours"].getData()
    np.testing.assert_array_equal(np.column_stack([x, y]), drawable_contours(refined))
    assert "otsu after adaptive equalization" in dialog.summary.text()


def test_every_search_adds_the_time_of_each_step_to_the_log(tmp_path):
    """D157: the log under the figure gets one entry per search, the newest last: the image and settings, the time
    of every step with its share of the whole, the longest marked, what was not timed, and the counts the times
    depend on. For contours every step of the detection and the refinement; for contacts and lines fewer."""
    from affine_ransac.release.contour_dialog import NOT_TIMED
    def pattern(x, y):
        return vertical_lines(x, y) | (np.hypot(x - 130, y - 100) < 15)
    s = replace(SETTINGS, pattern="contours", dark_contacts=False)
    dialog, path = open_dialog(tmp_path, s, shape_image(pattern, noise=5.0))
    entries = dialog.log_box.toPlainText().strip().split("\n\n")  # one per search so far
    entry = entries[-1]
    assert "tile.png, 300 × 200 px.  PATTERN contours, DETECTION otsu, REFINEMENT mid-level, UPSCALE 1" in entry
    steps = {line.split(" %  ")[1].replace("   <== the longest", ""): float(line.split(" s ")[0])
             for line in entry.splitlines() if " %  " in line}
    for step in ("threshold mask", "trace every kept region in its bounding box",
                 "interior level of every region (group pixels and select medians)",
                 "band level of every contour (from all edge points of its region)",
                 "edge position of every point, contour by contour",
                 "draw them on screen (again at every zoom and pan)", NOT_TIMED):
        assert step in steps, step
    assert entry.count("<== the longest") == 1
    total = float(entry.split(" s in all:")[0].split()[-1])
    assert abs(sum(steps.values()) - total) < 0.01 * len(steps) + 0.01  # nothing of the whole is left out
    assert "60,000 pixels searched. Mask: 3 regions; 3 kept, 0 smaller than MIN_AREA_PX" in entry
    assert "Boundaries around holes inside the kept regions: 0" in entry
    assert "5 contours (1 closed, 4 open)" in entry and "Most contours in one region: 2, with" in entry

    dialog.editors["pattern"].setCurrentText("contacts")  # another search: another entry, below the others
    settle(dialog)
    after = dialog.log_box.toPlainText().strip().split("\n\n")
    assert after[:-1] == entries
    assert "PATTERN contacts" in after[-1] and "detect the contacts" in after[-1] and "refine their edges" in after[-1]

    dialog.editors["denoise"].setCurrentText("total variation")  # D159: its loading and rounds apart, and their count
    settle(dialog)
    entry = dialog.log_box.toPlainText().strip().split("\n\n")[-1]
    assert "DENOISE total variation" in entry and "total variation: its rounds" in entry
    assert "total variation: load numba and its loops (first use in this process only)" in entry
    assert " ms each." in entry.split("Total variation: ")[1].split("\n")[0]


def test_enter_in_a_setting_does_not_close_the_window(tmp_path):
    dialog, _ = open_dialog(tmp_path)
    closed = []
    dialog.finished.connect(closed.append)
    QtTest.QTest.keyClick(dialog.editors["min_area_px"], QtCore.Qt.Key.Key_Return)
    assert closed == []


def test_apply_keeps_the_settings_for_the_next_run_and_cancel_does_not(tmp_path, monkeypatch):
    window = make_window(tmp_path)
    assert window.actions["contours"].isEnabled()

    def change_and(answer):
        def exec_(dialog):
            dialog.editors["min_area_px"].setValue(50)
            dialog.editors["edge_blur_px"].setValue(0.5)
            return answer
        return exec_
    monkeypatch.setattr(ContourDialog, "exec", change_and(0))  # Cancel
    window.diagnose_contours()
    assert window.settings().min_area_px == 20

    monkeypatch.setattr(ContourDialog, "exec", change_and(1))  # Apply to parameters
    window.diagnose_contours()
    assert (window.settings().min_area_px, window.settings().edge_blur_px) == (50, 0.5)
    window.close()


def open_band_image(tmp_path, monkeypatch, oas: bool = True, settings=None):
    """The window on a band image of holes and bars (test_release_design_side) whose folder lists its .oas clip
    (or none); pattern contours, detection band, the inner side from the design on."""
    from types import SimpleNamespace
    from affine_ransac.release import contour_dialog
    from test_release_design_side import CENTRES, FOV, write_clip, write_image
    image, clip = tmp_path / "CD000000.png", tmp_path / "SA000000.oas"
    write_image(image, CENTRES[0], seed=0)
    write_clip(clip, CENTRES[0])
    record = SimpleNamespace(tile_id="T0", image_path=image, oas_path=clip if oas else None, center_x_nm=0.0,
                             center_y_nm=0.0, fov_x_nm=FOV, fov_y_nm=FOV)
    monkeypatch.setattr(contour_dialog, "image_records", lambda folder: [record])
    style.setup()
    pg.mkQApp()
    s = settings or replace(SETTINGS, pattern="contours", detection="band", dark_contacts=True, min_area_px=5,
                            inner_from_design=True)
    dialog = ContourDialog(s, str(tmp_path))
    dialog.auto_box.setChecked(True)
    dialog.load_image(str(image))
    settle(dialog)
    return dialog


def test_with_the_inner_side_from_the_design_the_window_places_the_clip_and_keeps_one_side(tmp_path, monkeypatch):
    """D199: the window finds the image's clip in its folder's list as a run does, keeps the inside of every
    pattern and says where the clip lies; the contours left out and the clip are layers, off at start."""
    dialog = open_band_image(tmp_path, monkeypatch)
    text = dialog.summary.text()
    assert "background by the design" in text and "Inner side from the design: the clip placed" in text
    assert "of its outline on the white band; it draws the patterns." in text and "placed wrong" not in text
    with_side = len(dialog.layers["Refined contours"].getData()[0])
    for name in ("Left out by the design", "Design clip"):
        assert dialog.boxes[name].isEnabled() and not dialog.boxes[name].isChecked()
        assert not dialog.layers[name].isVisible()
        dialog.boxes[name].setChecked(True)
        assert dialog.layers[name].isVisible() and len(dialog.layers[name].getData()[0]) > 100
    entry = dialog.log_box.toPlainText().strip().split("\n\n")[-1]
    assert "inner side from the design: place the clip, keep the regions it says are inside" in entry
    assert "regions kept" in entry and "left out as background" in entry

    dialog.editors["inner_from_design"].setChecked(False)  # both sides of every band: more contours
    settle(dialog)
    assert len(dialog.layers["Refined contours"].getData()[0]) > with_side
    assert "Inner side" not in dialog.summary.text() and "background by the design" not in dialog.summary.text()
    assert not dialog.boxes["Design clip"].isEnabled() and not dialog.layers["Design clip"].isVisible()
    dialog.editors["inner_from_design"].setChecked(True)
    dialog.editors["detection"].setCurrentText("otsu")  # band only
    assert not dialog.editors["inner_from_design"].isEnabled() and not dialog.boxes["Design clip"].isEnabled()


def test_without_a_clip_the_window_keeps_both_sides_and_says_why(tmp_path, monkeypatch):
    dialog = open_band_image(tmp_path, monkeypatch, oas=False)
    assert dialog.summary.text().endswith(" No design clip (the image has no .oas clip): both sides of every band "
                                          "kept.")
    assert dialog.layers["Design clip"].getData()[0] is None  # nothing to draw


def test_without_the_folder_s_image_list_the_window_names_the_reason(tmp_path, monkeypatch):
    from affine_ransac.release import contour_dialog
    dialog = open_band_image(tmp_path, monkeypatch)
    def no_reader(folder):
        raise RuntimeError("no metadata reader")
    monkeypatch.setattr(contour_dialog, "image_records", no_reader)
    dialog.clips.clear()
    dialog.search()
    settle(dialog)
    assert "No design clip (the folder's image list could not be read: no metadata reader)" in dialog.summary.text()


def test_inner_contours_only_leaves_the_background_out_without_a_design(tmp_path):
    """D200: from the image alone; the background is named among the regions left out, and the setting is open with
    any detection (D201), unlike the inner side from the design."""
    from test_design_side import band_image
    s = replace(SETTINGS, pattern="contours", detection="band", dark_contacts=True, min_area_px=5, inner_contours=True)
    dialog, path = open_dialog(tmp_path, s, band_image())
    inner = find_contours(load_sem_image(path), **any_shape_options(s))[1]
    x, y = dialog.layers["Refined contours"].getData()
    np.testing.assert_array_equal(np.column_stack([x, y]), drawable_contours(inner))
    assert "Regions left out: 1 around other regions (the background)." in dialog.summary.text()
    assert not dialog.boxes["Design clip"].isEnabled()  # no design needed
    dialog.editors["inner_contours"].setChecked(False)
    settle(dialog)
    assert len(dialog.layers["Refined contours"].getData()[0]) > len(x)  # the outer contours too
    dialog.editors["detection"].setCurrentText("otsu")
    assert dialog.editors["inner_contours"].isEnabled() and not dialog.editors["inner_from_design"].isEnabled()


def test_the_regions_with_noisy_edges_are_named_and_drawn_on_request(tmp_path):
    """D202: the line names the regions left out for their noisy edges and the noise of those kept and left out;
    the layer of the contours left out is off at start and offered only with the limit on."""
    from test_noisy_edges import LIMIT, OPTIONS, shapes_image
    s = replace(SETTINGS, pattern="contours", max_edge_noise_px=LIMIT, **OPTIONS)
    dialog, path = open_dialog(tmp_path, s, shapes_image())
    refined = find_contours(load_sem_image(path), **any_shape_options(s))[1]
    x, y = dialog.layers["Refined contours"].getData()
    np.testing.assert_array_equal(np.column_stack([x, y]), drawable_contours(refined))
    text = dialog.summary.text()
    assert f"Regions left out: 2 with edge noise above {LIMIT:g} px." in text
    assert (f"Edge noise: the regions kept up to {refined.edge_noise.max():.2f} px (median "
            f"{refined.edge_noise.max():.2f}), those left out from {refined.noisy.edge_noise.min():.2f} px") in text
    box, layer = dialog.boxes["Left out: noisy edges"], dialog.layers["Left out: noisy edges"]
    assert box.isEnabled() and not box.isChecked() and not layer.isVisible()
    box.setChecked(True)
    x, y = layer.getData()
    assert layer.isVisible()
    np.testing.assert_array_equal(np.column_stack([x, y]), drawable_contours(refined.noisy))
    dialog.editors["max_edge_noise_px"].setValue(0.0)  # off: nothing left out, the layer not offered
    settle(dialog)
    assert not box.isEnabled() and not layer.isVisible() and "noise" not in dialog.summary.text()
    dialog.editors["pattern"].setCurrentText("contacts")
    assert not dialog.editors["max_edge_noise_px"].isEnabled()
