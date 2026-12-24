"""MaskReg opening one run file by itself (File > Open run file, D227), e.g. one the agent command wrote. Synthetic
folders: they show what the code does, nothing about the real images."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtWidgets

from affine_ransac.analysis import RANSAC_AFFINE
from affine_ransac.pipeline import RejectedPair
from affine_ransac.release import agent, app as release_app
from affine_ransac.release.analysis import TileContours
from affine_ransac.release.areas import Area
from affine_ransac.release.cache import (BACKUPS, CACHE_NAME, load_cache, load_run_file, run_arrays, save_cache,
                                         write_run)
from affine_ransac.release.pins import Pin
from affine_ransac.release.store import STORE_NAME
from affine_ransac.release.views import CONTOURS, StitchingView
from test_analysis import write_contour_folder
from test_release import make_window, wait
from test_release_store import GRID, grid_run, write_grid_folder, write_settings
from test_release_test_run import CORNER, log_of, run_files

# rows measured forward only (D192): the stitching in measurement order places one row and warns, as known
pytestmark = pytest.mark.filterwarnings("ignore:SEM, measurement order stitching incomplete:UserWarning")


def write_part_run(data, records, path, settings=GRID):
    """A run of the images CORNER alone, saved as a run file of its own, as the agent command saves one."""
    result = grid_run(data, [records[k] for k in CORNER], settings)
    write_run(run_arrays(result), path)
    return result


def chosen_areas(areas):
    """The Areas window, closed with OK having these areas."""
    class Window:
        def __init__(self, result, parent):
            pass

        def exec(self):
            return True

        def areas(self):
            return areas

        def deleteLater(self):
            pass
    return Window


def test_a_run_file_opens_by_itself_and_the_folders_saved_run_stays_as_it_was(tmp_path, monkeypatch):
    """A run of 4 of the folder's 9 images opens from its file with its own numbers. Areas drawn go into that file; the
    calibration chooser and Restart analysis give test runs of the same 4 images and leave the file as it is; the
    folder's saved run changes only when the whole folder is analysed."""
    data, path = tmp_path / "data", tmp_path / "runs" / "part.npz"
    records = write_grid_folder(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    window = make_window(tmp_path)
    write_settings(window)
    window.open_folder(str(data))
    wait(window)
    saved, recent = (data / CACHE_NAME).read_bytes(), window.recent_folders()
    part = write_part_run(data, records, path, window.settings())

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    window.actions["open_run"].trigger()
    wait(window)
    images = [str(records[k].image_path) for k in CORNER]
    assert window.result.image_paths == images and window.result.tile_ids == ["T0", "T1", "T3", "T4"]
    np.testing.assert_array_equal(window.result.moving.residuals, part.moving.residuals)
    assert window.windowTitle().endswith("data - run file part.npz")
    assert window.status.idle.text().startswith("data: run file part.npz, 4 tiles, ")
    assert window.recent_folders() == recent and window.preferences.value("last_run_folder") == str(path.parent)
    assert window.actions["whole_folder"].isEnabled()

    drawn = Area("Corner", (-700.0, 0.0), (0.0, 700.0))
    monkeypatch.setattr(release_app, "AreasDialog", chosen_areas([drawn]))
    window.edit_areas()
    wait(window)
    assert load_run_file(path)[0].areas == [drawn] and f"saved with the run: {path}" in log_of(window)
    assert (data / CACHE_NAME).read_bytes() == saved
    kept = path.read_bytes()

    window.choose("calibration", RANSAC_AFFINE)  # the calibration alone
    wait(window)
    assert "Redone: the calibration (calibration moving window → RANSAC affine)" in log_of(window)
    assert window.result.unsaved and window.result.run_file == "" and window.result.areas == [drawn]
    assert window.windowTitle().endswith("data - run again from a run file")
    assert window.status.idle.text().startswith("data: run again from a run file, not saved  |  4 tiles")
    monkeypatch.setattr(release_app, "AreasDialog", chosen_areas([]))
    window.edit_areas()  # areas drawn on it are not saved either
    assert not window.busy and window.result.areas == [] and path.read_bytes() == kept

    window.open_run_file(str(path))
    wait(window)
    window.actions["restart"].trigger()  # RANSAC affine is the current parameter now: the calibration alone again
    wait(window)
    window.open_run_file(str(path))
    wait(window)
    window.actions["restart_images"].trigger()
    wait(window)
    assert window.result.part_of == 9 and window.result.run_file == "" and window.result.image_paths == images
    assert path.read_bytes() == kept and not (path.parent / BACKUPS).exists()
    assert (data / CACHE_NAME).read_bytes() == saved and not (data / BACKUPS).exists()
    assert run_files(data, tmp_path) == [data / CACHE_NAME] and window.recent_folders() == recent

    window.actions["whole_folder"].trigger()
    wait(window)
    assert window.result.part_of == 0 and len(load_cache(data, tmp_path / "user cache")[0].tile_ids) == 9
    assert (data / BACKUPS).exists() and path.read_bytes() == kept
    window.close()


@pytest.mark.filterwarnings("ignore::UserWarning")  # the measuring tool's summary table, left out
def test_what_the_agent_command_writes_opens_and_is_never_saved_as_the_folders_run(tmp_path, capsys):
    """On a contour CSV folder, which has no image list: the calibration redone and the restart (of every CSV) are not
    saved either, until the whole folder is analysed."""
    data, path = tmp_path / "data", tmp_path / "first.npz"
    data.mkdir()
    write_contour_folder(data)
    assert agent.main(["run", str(data), "--out", str(path)]) == 0
    window = make_window(tmp_path)
    window.open_folder(str(data))
    wait(window)
    saved, kept = (data / CACHE_NAME).read_bytes(), path.read_bytes()
    window.open_run_file(str(path))
    wait(window)
    assert len(window.result.tile_ids) == 6 and window.windowTitle().endswith("data - run file first.npz")

    window.choose("calibration", RANSAC_AFFINE)  # the calibration alone
    wait(window)
    assert "Redone: the calibration" in log_of(window) and window.result.unsaved
    window.choose("max_match_nm", 60.0)  # from the stitching
    wait(window)
    assert window.result.settings.max_match_nm == 60.0 and window.result.unsaved and len(window.result.tile_ids) == 6
    assert (data / CACHE_NAME).read_bytes() == saved and path.read_bytes() == kept and not (data / BACKUPS).exists()
    with pytest.raises(ValueError, match="never saved"):
        save_cache(window.result, tmp_path / "user cache")

    window.actions["whole_folder"].trigger()
    wait(window)
    assert not window.result.unsaved and (data / CACHE_NAME).read_bytes() != saved and (data / BACKUPS).exists()
    window.close()


def test_a_file_that_is_no_run_file_is_refused_in_words_and_the_run_shown_stays(tmp_path, monkeypatch):
    data, path = tmp_path / "data", tmp_path / "part.npz"
    records = write_grid_folder(data)
    result = write_part_run(data, records, path)
    arrays = run_arrays(result)
    (tmp_path / "damaged.npz").write_bytes(path.read_bytes()[:2000])
    np.savez(tmp_path / "other.npz", dx=np.zeros(3), dy=np.zeros(3))
    np.savez(tmp_path / "lacks.npz", **{name: a for name, a in arrays.items() if name != "centers"})
    grid_run(data, records[:4], store=release_app.store_for(data, None, print))
    shutil.copy(next((data / STORE_NAME).glob("*.npz")), tmp_path / "image.npz")
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args: said.append(args[2]))
    window = make_window(tmp_path)
    window.open_run_file(str(path))
    wait(window)
    shown = window.result

    for name in ("damaged", "other", "lacks", "image"):
        window.open_run_file(str(tmp_path / f"{name}.npz"))
        wait(window)
    assert said == ["damaged.npz cannot be read: it is damaged or not an .npz file.",
                    "other.npz is not a MaskReg run file. The log lists what it holds.",
                    "lacks.npz is not a complete MaskReg run file. Missing: centers is not a file in the archive",
                    "image.npz is not a MaskReg run file. The log lists what it holds."]
    assert "!! other.npz is not a MaskReg run file. It holds 2 arrays: dx, dy" in log_of(window)
    assert window.result is shown and window.folder == str(data)
    window.close()


def shown_as_formatting(widget, tag) -> list[str]:
    """The texts of this widget's labels that Qt would read this tag of as formatting."""
    plain = QtCore.Qt.TextFormat.PlainText
    return [label.text() for label in widget.findChildren(QtWidgets.QLabel)
            if tag in label.text() and label.textFormat() != plain]


def test_text_of_a_run_is_shown_as_it_is_written_never_read_as_formatting(tmp_path, monkeypatch):
    """HTML tags in every name, log line and setting of a run, opened by itself and as its folder's saved run (D227):
    each is shown as written, in the labels, the details, the legend and the message boxes."""
    tag, data, path = "<img src='x'>", tmp_path / "data", tmp_path / "tagged.npz"
    records = write_grid_folder(data)
    run = grid_run(data, [records[k] for k in CORNER])
    pair = run.stitch.pairs.pop(0)
    run.stitch.rejected.append(RejectedPair(pair.i, pair.j, pair.box, 9, 1, True))  # one overlap not matched
    everywhere = Area(tag, (-1e6, 1e6), (-1e6, 1e6))
    images = [str(data / f"{tag}{Path(p).name}") for p in run.image_paths]
    tagged = replace(run, tile_ids=[f"{tag}{name}" for name in run.tile_ids], image_paths=images, version=tag, analysis=0,
                     areas=[everywhere], pins=[Pin(Path(images[0]).name, (0.0, 0.0), rest_of_stripe=True)],
                     slipped=[(0, 1)], log=run.log + [f"!! {tag}"], folder=str(tmp_path / tag),
                     settings=replace(run.settings, stitch_method=tag, detection=tag, refinement=tag, denoise=tag,
                                      equalize=tag))
    write_run(run_arrays(tagged), path)
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args: said.append(args[2]))
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *args: said.append(args[2]))
    window = make_window(tmp_path)
    window.open_run_file(str(path))
    wait(window)
    window.registration_view.areas.set_selected([0])
    wait(window)  # calibrated on its own (D228)
    view, shown = window.stitching_view, "&lt;img src='x'&gt;"
    for tile in range(4):
        view.select(("tile", tile))
        assert view.details.toPlainText().startswith(f"{tag}{run.tile_ids[tile]}")
    view.select(("tile", 1))  # measured after the first image in its stripe
    assert f"by the pin of {tag}" in view.details.toPlainText()
    view.select(("overlap", pair.i, pair.j))
    assert view.details.toPlainText().startswith(f"Overlap {tag}")
    outline = np.array([(-9, -9), (9, -9), (9, 9), (-9, -9), (np.nan, np.nan)], dtype=np.float32)
    view.set_contours(TileContours(np.array([0]), np.array([0, 5]), outline, outline, np.zeros((1, 2)), np.zeros((1, 2))))
    legend = [label.text for _, label in view.plot.legend.items]  # as drawn: HTML
    assert {f"{name} ({shown})" for name in CONTOURS} <= set(legend) and not any(tag in text for text in legend)
    assert f"{shown}{run.tile_ids[pair.i]}: measured contacts in the overlap" in legend
    assert shown in view.status.text() and shown in window.registration_view.summary.text()
    assert tag in window.status.idle.text() and shown_as_formatting(window, tag) == []

    contours = replace(window.result, settings=replace(run.settings, pattern="contours"))
    assert shown in StitchingView(contours, False).status_text()  # its findings are log lines

    window.actions["restart"].trigger()  # the message names the folder
    wait(window)
    write_run(run_arrays(tagged), data / CACHE_NAME)
    window.open_folder(str(data))  # made by another version: the question names it
    wait(window)
    assert len(said) == 2 and all(shown in text and tag not in text for text in said)
    assert shown_as_formatting(window, tag) == []
    window.close()


def test_a_run_file_opens_without_its_data_folder_and_a_restart_says_what_is_missing(tmp_path, monkeypatch):
    data, path = tmp_path / "data", tmp_path / "part.npz"
    records = write_grid_folder(data)
    write_part_run(data, records, path)
    data.rename(tmp_path / "moved")
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args: said.append(args[2]))
    window = make_window(tmp_path)
    write_settings(window, max_match_nm=60.0)
    window.open_run_file(str(path))
    wait(window)
    assert len(window.result.tile_ids) == 4 and window.result.settings.moving_window_um == GRID.moving_window_um

    window.actions["restart"].trigger()
    wait(window)
    assert said == [f"The data folder {data} is not there."] and not data.exists()
    assert window.result.run_file == str(path)

    window.preferences.setValue("settings", json.dumps(asdict(window.result.settings)))
    window.choose("calibration", RANSAC_AFFINE)  # the calibration alone needs nothing but the file
    wait(window)
    assert window.result.settings.calibration == RANSAC_AFFINE and window.result.unsaved and len(said) == 1
    assert not data.exists()
    window.close()
