"""MaskReg's store of every image's extraction and the restarts that use it (release/store.py, D193), on synthetic
folders: they show what the code does, nothing about the real images."""

import json
import os
import shutil

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from affine_ransac import analysis
from affine_ransac.analysis import Settings, any_shape_options, tile_options
from affine_ransac.fitting.moving_window import MovingWindowResult
from affine_ransac.pipeline import process_tile
from affine_ransac.release import analysis as release_analysis
from affine_ransac.release import app as release_app
from affine_ransac.release.analysis import (ANALYSIS, COMMON, DEFAULTS, AnalysisFailed, _timed_edge_tile,
                                           analyse_folder, calibration_only, measure_contact_sizes, read_contours,
                                           recalibrated)
from affine_ransac.release.cache import CACHE_NAME, load_cache, save_cache
from affine_ransac.release.store import (STORE_NAME, Store, StoreError, StoredOutlines, store_for, store_paths)
from test_pipeline import FOV, LATTICE, visible, write_design, write_tile
from test_release import analysed_scan, make_window, row_steps, wait
from test_release_versions import RESULTS, fingerprint, write_lossless_image_folder

# rows measured forward only (D192): the stitching in measurement order places one row and warns, as known
pytestmark = pytest.mark.filterwarnings("ignore:SEM, measurement order stitching incomplete:UserWarning")

STEP = 600.0  # nm between neighbouring images of the grid (fields of FOV = 720 nm: overlaps of 120 nm)
# the grid's settings: the contact layer of write_design, Otsu (no bright band), windows shorter than the grid
GRID = Settings(layer=1, datatype=0, detection="otsu", moving_window_um=1.0, moving_step_um=0.5)


def write_grid_folder(folder, rows=3, columns=3) -> list:
    """rows x columns synthetic SEM images with their .oas files, named CD000000.jpg ... in measurement order: rows
    along x, each next row lower, x back to its start (the user's raster, D192); with 3 x 3 an inner image has 8
    neighbours. Each image off by a seeded stage error. Returns the records as the metadata reader gives them."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    records = []
    for k in range(rows * columns):
        row, column = divmod(k, columns)
        nominal = np.array([(column - (columns - 1) / 2) * STEP, ((rows - 1) / 2 - row) * STEP])
        write_tile(folder / f"CD{k:06d}.jpg", nominal + rng.normal(0, 2.0, 2), seed=k)
        write_design(folder / f"CD{k:06d}.oas", visible(LATTICE - nominal, margin=0))
        records.append(SimpleNamespace(tile_id=f"T{k}", image_path=folder / f"CD{k:06d}.jpg",
                                       oas_path=folder / f"CD{k:06d}.oas", center_x_nm=float(nominal[0]),
                                       center_y_nm=float(nominal[1]), fov_x_nm=FOV, fov_y_nm=FOV))
    return records


def grid_run(folder, records, settings=GRID, lines=None, **options):
    return analyse_folder(folder, "images", settings, records,
                          log=(lambda line: None) if lines is None else lines.append, **options)


def sent(record, layer=(1, 0)) -> tuple:
    """What load_image_tiles sends process_tile for this record (besides the options)."""
    return (record.image_path, record.oas_path, (record.center_x_nm, record.center_y_nm),
            (record.fov_x_nm, record.fov_y_nm), layer)


def assert_same(a, b):
    """The same array to the last bit, of the same type."""
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape
    assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def assert_same_run(a, b):
    """Two runs give the same numbers: the stitchings, the contacts, the observations and the calibration."""
    for name in ("centers", "sizes", "stripe", "sem_nm", "design_nm", "stripe_direction", "group"):
        assert_same(getattr(a, name), getattr(b, name))
    for name in ("sem_points", "design_points", "members"):
        assert len(getattr(a, name)) == len(getattr(b, name))
        for x, y in zip(getattr(a, name), getattr(b, name)):
            assert_same(x, y)
    for name in ("stitch", "design_stitch"):
        assert_same(getattr(a, name).corrections, getattr(b, name).corrections)
    for f in fields(a.observations):
        assert_same(getattr(a.observations, f.name), getattr(b.observations, f.name))
    assert_same_moving(a.moving, b.moving)
    assert a.slipped == b.slipped and a.settings == b.settings


def assert_same_moving(a: MovingWindowResult, b: MovingWindowResult):
    for f in fields(MovingWindowResult):
        assert_same(getattr(a, f.name), getattr(b, f.name))


def test_the_key_follows_what_the_extraction_is_sent_and_its_files(tmp_path):
    """The key is built from what the worker is sent: every option, the centre and the field change it, as do the size
    and time of the image and .oas files; no stitching or calibration parameter does, nor where the folder is."""
    record, = write_grid_folder(tmp_path / "data", 1, 1)
    store = Store(tmp_path / "store")

    def key(s=GRID, values=sent(record)):
        return store.entry("contacts", values[:2], (values[2:], tile_options(s))).key
    base = key()
    for name, value in tile_options(GRID).items():  # every option process_tile is sent
        if name == "match_design":  # sent as `not realign`
            changed = replace(GRID, realign=True)
        else:
            new = (not value) if isinstance(value, bool) else value + "x" if isinstance(value, str) else value + 1
            changed = replace(GRID, **{name: new})
        assert key(changed) != base, name
    image, oas, center, fov, layer = sent(record)
    assert key(values=(image, oas, (center[0] + 0.5, center[1]), fov, layer)) != base
    assert key(values=(image, oas, center, (fov[0], fov[1] + 1), layer)) != base
    assert key(values=(image, oas, (int(center[0]), int(center[1])), fov, layer)) == base  # 0 or 0.0: the same

    for name in COMMON:  # the stitching's, the design pairing's, the in-image map's and the calibration's
        value = getattr(GRID, name)
        new = ((not value) if isinstance(value, bool) else "image by image" if name == "stitch_method"
               else "RANSAC affine" if name == "calibration" else value + 1)
        assert key(replace(GRID, **{name: new})) == base, name
    moved = tmp_path / "moved"  # the same files elsewhere: the same key
    moved.mkdir()
    for path in (image, oas):
        shutil.copy2(path, moved)
    assert key(values=(moved / image.name, moved / oas.name, center, fov, layer)) == base
    stat = os.stat(image)
    os.utime(image, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10 ** 9))  # the image's time
    assert key() != base
    os.utime(image, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert key() == base
    with open(oas, "ab") as f:  # the .oas file's size
        f.write(b"\0")
    assert key() != base

    contours = store.entry("contours", [image], (fov, any_shape_options(GRID))).key
    assert contours != base  # another kind of extraction
    assert store.entry("contours", [image], (fov, any_shape_options(replace(GRID, max_match_nm=60.0)))).key == contours
    assert store.entry("contours", [image], (fov, any_shape_options(replace(GRID, upscale=2)))).key != contours


def test_a_stored_extraction_comes_back_to_the_last_bit(tmp_path):
    """Contacts: every array, scalar and outline of process_tile's result but the pixels; the outlines read only when
    asked for. Contours: what the stitching by contours takes."""
    record, = write_grid_folder(tmp_path / "data", 1, 1)
    store = store_for(tmp_path / "data", None, print)
    for s in (GRID, replace(GRID, refinement="none")):  # refined, and the detection itself
        tile = process_tile(*sent(record), **tile_options(s))
        entry = store.entry("contacts", sent(record)[:2], (sent(record)[2:], tile_options(s)))
        assert entry.write_tile(tile) == ""
        back, problem = entry.tile(sent(record))
        assert problem == "" and back.image is None and back.shape == tile.image.shape
        for name in ("otsu", "refined"):
            ours, stored = getattr(tile, name), getattr(back, name)
            assert_same(ours.centers, stored.centers)
            assert_same(ours.areas, stored.areas)
            assert isinstance(stored.contours, StoredOutlines) and len(stored.contours) == len(ours.contours) > 40
            for a, b in zip(ours.contours, stored.contours):
                assert_same(a, b)
            assert (ours.threshold, ours.left_out) == (stored.threshold, stored.left_out)
        assert_same(tile.design.centers, back.design.centers)
        assert_same(tile.design.shift_nm, back.design.shift_nm)
        assert [getattr(tile.design, n) for n in ("reversed", "match_fraction", "ok", "ambiguous")] == \
            [getattr(back.design, n) for n in ("reversed", "match_fraction", "ok", "ambiguous")]
        assert (tile.pixel_size_nm, tile.seconds, tile.low_contrast, tile.oas_path) == \
            (back.pixel_size_nm, back.seconds, back.low_contrast, back.oas_path)
        assert_same(tile.center_nm, back.center_nm)
        assert_same(tile.fov_nm, back.fov_nm)
        assert_same(tile.sem_points_nm(), back.sem_points_nm())

    options = any_shape_options(GRID)
    *found, problem = _timed_edge_tile(str(record.image_path), (FOV, FOV), options)
    entry = store.entry("contours", [record.image_path], ((FOV, FOV), options))
    assert problem == "" and entry.write_edges(found) == ""
    (points, closed, opened, pixel), seconds, counts = found
    ((back, back_closed, back_open, back_pixel), back_seconds, back_counts), problem = entry.edges()
    assert problem == "" and len(points.xy) > 1000
    assert_same(points.xy, back.xy)
    assert_same(points.normals, back.normals)
    assert (points.step_nm, closed, opened, pixel, seconds, counts) == \
        (back.step_nm, back_closed, back_open, back_pixel, back_seconds, back_counts)


def test_a_run_from_the_store_gives_the_numbers_of_a_run_without_it(tmp_path):
    """The same folder and parameters give the same numbers with and without the store (ANALYSIS unchanged): the
    guard folder of test_release_versions to its recorded numbers, and the grid to the last bit, whether its images
    were extracted and stored or read from the store."""
    (tmp_path / "guard").mkdir()
    records = write_lossless_image_folder(tmp_path / "guard")
    store = store_for(tmp_path / "guard", None, print)
    s = replace(DEFAULTS, detection="otsu")
    for expected in ("Images: 0 read from the store, 4 extracted", "Images: 4 read from the store, 0 extracted"):
        lines = []
        result = analyse_folder(tmp_path / "guard", "images", s, records, log=lines.append, store=store)
        assert expected in lines and fingerprint(result) == pytest.approx(RESULTS[ANALYSIS]["images"], abs=1e-6)

    records = write_grid_folder(tmp_path / "grid")
    store = store_for(tmp_path / "grid", None, print)
    fresh = grid_run(tmp_path / "grid", records)
    stored, read = [], []
    assert_same_run(grid_run(tmp_path / "grid", records, lines=stored, store=store), fresh)
    assert_same_run(grid_run(tmp_path / "grid", records, lines=read, store=store), fresh)
    assert "Images: 0 read from the store, 9 extracted" in stored and "Images: 9 read from the store, 0 extracted" in read
    assert "Sample tiles matched to their design: 3 of 3" in read  # the sample check, on stored tiles
    assert not [line for line in read if line.startswith("Timing:")]  # nothing extracted: no extraction times
    assert len(list(store.folder.glob("*.npz"))) == 9 and not list(store.folder.glob("*.part"))


def test_a_contours_run_from_the_store_places_the_images_as_without_it(tmp_path):
    """Pattern contours (D156): the images stored are placed by their contours as when extracted."""
    records = write_grid_folder(tmp_path)
    store = store_for(tmp_path, None, print)
    s = replace(GRID, pattern="contours")
    found = []
    for use in (None, store, store):
        lines = []
        try:  # calibrated if its contacts were measured against the design as patterns (D209), else stopped
            result = grid_run(tmp_path, records, s, lines, store=use)
        except AnalysisFailed as stopped:
            result = stopped.result
        found.append((result, lines))
    (fresh, _), (first, stored), (again, read) = found
    assert "Images: 0 read from the store, 9 extracted" in stored and "Images: 9 read from the store, 0 extracted" in read
    for result, lines in found[1:]:
        assert_same(result.stitch.corrections, fresh.stitch.corrections)
        assert [line for line in lines if line.startswith(("Overlaps after", "9 images:"))] == \
            [line for line in found[0][1] if line.startswith(("Overlaps after", "9 images:"))]
    assert not [line for line in read if line.startswith("Contour extraction work:")]  # nothing extracted


def counted_extraction(monkeypatch) -> list:
    """The names of the images process_tile extracts from now on (in this process: the sample tiles, and the others
    with a thread pool)."""
    extracted, original = [], analysis.process_tile

    def counting(*args, **kwargs):
        extracted.append(Path(args[0]).name)
        return original(*args, **kwargs)
    monkeypatch.setattr(analysis, "process_tile", counting)
    return extracted


def test_a_store_holding_some_images_extracts_only_the_others(tmp_path, monkeypatch):
    records = write_grid_folder(tmp_path)
    store = store_for(tmp_path, None, print)
    grid_run(tmp_path, records, store=store)
    for name in ("CD000002.jpg.npz", "CD000004.jpg.npz"):  # a worker's tile and a sample tile
        (store.folder / name).unlink()
    kept = {path.name: path.stat().st_mtime_ns for path in store.folder.glob("*.npz")}
    extracted, lines = counted_extraction(monkeypatch), []
    with ThreadPoolExecutor(2) as pool:
        grid_run(tmp_path, records, lines=lines, pool=pool, store=store)
    assert sorted(extracted) == ["CD000002.jpg", "CD000004.jpg"]
    assert "Images: 7 read from the store, 2 extracted" in lines
    assert {path.name: path.stat().st_mtime_ns for path in store.folder.glob("*.npz") if path.name in kept} == kept
    assert len(list(store.folder.glob("*.npz"))) == 9


def test_restart_from_the_images_extracts_every_image_and_stores_it_anew(tmp_path, monkeypatch):
    records = write_grid_folder(tmp_path)
    grid_run(tmp_path, records, store=store_for(tmp_path, None, print))
    store = store_for(tmp_path, None, print, read=False)
    for path in store.folder.glob("*.npz"):
        os.utime(path, (1e9, 1e9))  # stored long ago
    extracted, lines = counted_extraction(monkeypatch), []
    with ThreadPoolExecutor(2) as pool:
        grid_run(tmp_path, records, lines=lines, pool=pool, store=store)
    assert len(extracted) == 9
    assert "Images: 0 read from the store, 9 extracted (Restart from the images: the store was not read)" in lines
    assert all(path.stat().st_mtime > 1.5e9 for path in store.folder.glob("*.npz"))  # every file replaced


def test_a_cancelled_run_keeps_the_images_it_finished_and_the_next_run_goes_on_from_there(tmp_path):
    class Stop(Exception):
        pass

    def progress(fraction, stage):
        if stage == "Loading tile 5 of 9":  # the three sample tiles and two of the others are done
            raise Stop
    records = write_grid_folder(tmp_path)
    store = store_for(tmp_path, None, print)
    with ThreadPoolExecutor(1) as pool, pytest.raises(Stop):
        grid_run(tmp_path, records, progress=progress, pool=pool, store=store)
    finished = len(list(store.folder.glob("*.npz")))  # and the tile in hand, finished on the way out
    assert 5 <= finished <= 6 and not list(store.folder.glob("*.part"))
    lines = []
    grid_run(tmp_path, records, lines=lines, store=store)
    assert f"Images: {finished} read from the store, {9 - finished} extracted" in lines


def test_an_unreadable_or_foreign_file_counts_as_not_stored_and_a_failed_write_does_not_stop_the_run(tmp_path):
    records = write_grid_folder(tmp_path / "data")
    store = store_for(tmp_path / "data", None, print)
    fresh = grid_run(tmp_path / "data", records, store=store)
    (store.folder / "CD000004.jpg.npz").write_bytes(b"damaged")  # e.g. a copy interrupted
    foreign = store.folder / "CD000005.jpg.npz"  # the right key, another layout: an array missing
    with np.load(foreign) as arrays:
        content = {name: arrays[name] for name in arrays.files if name != "refined/points"}
    with open(foreign, "wb") as f:
        np.savez_compressed(f, **content)
    lines = []
    assert_same_run(grid_run(tmp_path / "data", records, lines=lines, store=store), fresh)
    assert "Images: 7 read from the store, 2 extracted" in lines
    problem, = [line for line in lines if "could not be read" in line]
    assert problem.startswith("!! 2 stored image(s) could not be read, so they were extracted again:")
    # not a zip file: numpy would take it for pickled data, which the store never reads
    assert "CD000004.jpg.npz (ValueError" in problem and "CD000005.jpg.npz (KeyError" in problem
    lines = []
    grid_run(tmp_path / "data", records, lines=lines, store=store)  # both stored again
    assert "Images: 9 read from the store, 0 extracted" in lines

    lines = []
    nowhere = Store(tmp_path / "gone" / STORE_NAME)  # a folder no longer there: every write fails
    assert_same_run(grid_run(tmp_path / "data", records, lines=lines, store=nowhere), fresh)
    failed = [line for line in lines if line.startswith("!! The store could not be written")]
    assert len(failed) == 1 and failed[0].endswith("the run goes on without storing")


def test_the_store_is_beside_the_run_file_in_the_data_folder_or_else_in_the_user_cache(tmp_path):
    data, user, lines = tmp_path / "data", tmp_path / "user", []
    data.mkdir()
    assert store_for(data, user, lines.append).folder == data / STORE_NAME
    (data / STORE_NAME).rmdir()
    (data / STORE_NAME).write_text("a file: the data folder's store cannot be made")
    assert store_for(data, user, lines.append).folder == store_paths(data, user)[1] and lines == []
    assert store_paths(data, user)[1].parent == user and store_paths(data, user)[1].name.endswith(STORE_NAME)
    assert store_for(data, None, lines.append) is None  # nowhere to write: the run goes on without it
    assert lines[0].startswith("!! The store cannot be written") and "nothing is stored" in lines[0]


def test_stored_tiles_hold_no_pixels_and_read_their_outlines_when_asked(tmp_path, monkeypatch):
    """The tiles a run reads from the store hold neither their pixels nor their outlines: the contact sizes and Load
    contours read the outlines from the store, and give what they give on extracted tiles. Outlines stored again with
    other settings are no longer the run's: measuring then says to restart."""
    records = write_grid_folder(tmp_path)
    store = store_for(tmp_path, None, print)
    fresh = grid_run(tmp_path, records, keep_tiles=True)
    grid_run(tmp_path, records, store=store)
    again = grid_run(tmp_path, records, keep_tiles=True, store=store)
    tiles = again.tiles.tiles
    assert all(t.image is None and isinstance(t.otsu.contours, StoredOutlines) for t in tiles)
    expected = measure_contact_sizes(fresh, 5.0)
    measured = measure_contact_sizes(again, 5.0)
    assert_same(measured.sem, expected.sem)
    assert_same(measured.design, expected.design)

    def not_detected(*args):
        raise AssertionError("detected again")
    monkeypatch.setattr(release_analysis, "_tile_contours", not_detected)
    lines = []
    with ThreadPoolExecutor(1) as pool:
        loaded = read_contours(again, log=lines.append, pool=pool, store=store)
    monkeypatch.undo()
    expected = read_contours(fresh)
    assert lines == ["Contours of 9 of 9 tiles read from the store, the others detected again"]
    for f in fields(loaded):
        assert_same(getattr(loaded, f.name), getattr(expected, f.name))

    grid_run(tmp_path, records, replace(GRID, min_area_px=GRID.min_area_px + 1), store=store)  # stored anew
    with pytest.raises(StoreError, match="restart the analysis"):
        measure_contact_sizes(again, 5.0)


def test_the_calibration_alone_is_redone_when_only_its_parameters_change(tmp_path, monkeypatch):
    """The calibration-only restart gives what a full run with those parameters gives, without reading or stitching
    anything; after the run file was saved and loaded too. Any other change, a run of another ANALYSIS, a failed run
    or a run file without what the calibration takes: not calibration only."""
    records = write_grid_folder(tmp_path)
    store = store_for(tmp_path, None, print)
    shown = grid_run(tmp_path, records, store=store)
    save_cache(shown, tmp_path / "user")
    loaded, _ = load_cache(tmp_path, tmp_path / "user")
    changes = [replace(GRID, moving_window_um=0.8), replace(GRID, moving_step_um=0.25),
               replace(GRID, moving_window_per_stripe=True)]
    full = [grid_run(tmp_path, records, s, store=store) for s in changes]
    assert all(calibration_only(shown, s) and calibration_only(loaded, s) for s in changes)
    assert not calibration_only(shown, GRID)  # nothing changed: a restart
    assert not calibration_only(shown, replace(changes[0], max_match_nm=30.0))  # the stitching too
    assert not calibration_only(shown, replace(changes[0], min_area_px=30))  # the extraction too
    assert not calibration_only(replace(shown, analysis=ANALYSIS - 1), changes[0])
    assert not calibration_only(replace(shown, moving=None), changes[0])  # a failed run
    assert not calibration_only(replace(shown, observations=None), changes[0])  # a run file saved before

    def not_called(*args, **kwargs):
        raise AssertionError("read, stitched or merged again")
    for name in ("load_image_tiles", "read_contour_folder", "stitch_sem", "stitch_tiles", "stitch_design",
                 "stitch_image_by_image", "merge_observations", "design_errors_after_stitching"):
        monkeypatch.setattr(release_analysis, name, not_called)
    for run in (shown, loaded):
        for s, expected in zip(changes, full):
            lines = []
            redone = recalibrated(run, s, lines.append)
            assert_same_moving(redone.moving, expected.moving)
            assert redone.settings == expected.settings and redone.sem_nm is run.sem_nm
            assert redone.log[:len(run.log)] == run.log and redone.log[len(run.log)] == lines[0]
    assert lines[0] == ("Reused: the extraction and the stitching. Redone: the calibration "
                        "(moving_window_per_stripe False → True)")


def test_a_contour_csv_run_has_its_calibration_redone_alone_too(tmp_path, monkeypatch):
    shown = analysed_scan(tmp_path, row_steps())
    s = replace(shown.settings, moving_window_um=2.0)
    full = analyse_folder(tmp_path, "contour CSV", s, log=lambda line: None)
    monkeypatch.setattr(release_analysis, "read_contour_folder", lambda folder: pytest.fail("read again"))
    lines = []
    assert calibration_only(shown, s)
    assert_same_moving(recalibrated(shown, s, lines.append).moving, full.moving)
    assert lines[0] == ("Reused: the contacts read from the files and the stitching. Redone: the calibration "
                        "(moving_window_um 3.0 → 2.0)")


def write_settings(window, **values):
    window.preferences.setValue("settings", json.dumps({"detection": "otsu", "moving_window_um": 1.0,
                                                        "moving_step_um": 0.5, **values}))


def test_maskreg_restarts_from_the_store_or_redoes_the_calibration_alone(tmp_path, monkeypatch):
    """In the window, on a 3 x 3 grid of rows: the first run extracts and stores every image; a stitching parameter
    changed, the restart reads them all from the store; only the moving window changed, only the calibration is
    redone, the SEM images loaded staying; Restart from the images extracts them all again; Load contours reads the
    outlines from the store."""
    data = tmp_path / "data"
    records = write_grid_folder(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    window = make_window(tmp_path)
    assert window.actions["restart_images"].text() == "Restart from the &images"
    assert not window.actions["restart_images"].isEnabled()  # no folder yet
    write_settings(window)

    def log():
        return window.log_view.toPlainText()
    window.open_folder(str(data))
    wait(window)
    assert "Images: 0 read from the store, 9 extracted" in log() and window.actions["restart_images"].isEnabled()
    assert f"Store: {data / STORE_NAME}, 9 image(s)" in log()

    write_settings(window, max_match_nm=60.0)
    window.restart()
    wait(window)
    assert "Images: 9 read from the store, 0 extracted" in log() and window.result.settings.max_match_nm == 60.0

    window.load_images()
    wait(window)
    read = log().count("Images: ")
    write_settings(window, max_match_nm=60.0, moving_window_um=0.8)
    window.restart()
    wait(window)
    assert "=== Redoing the calibration of" in log() and log().count("Images: ") == read
    assert ("Reused: the extraction and the stitching. Redone: the calibration (moving_window_um 1.0 → 0.8)"
            in log())
    assert window.result.settings.moving_window_um == 0.8 and window.images is not None
    assert len(window.stitching_view.image_items) == 9  # the SEM images loaded stay
    assert load_cache(data, tmp_path / "user cache")[0].settings.moving_window_um == 0.8

    window.actions["restart_images"].trigger()
    wait(window)
    assert "Images: 0 read from the store, 9 extracted (Restart from the images: the store was not read)" in log()
    window.load_contours()
    wait(window)
    assert "Contours of 9 of 9 tiles read from the store, the others detected again" in log()
    window.close()


def test_a_reopened_run_has_its_calibration_redone_alone_unless_saved_before_it_could_be(tmp_path, monkeypatch):
    data = tmp_path / "data"
    records = write_grid_folder(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    window = make_window(tmp_path)
    write_settings(window)
    window.open_folder(str(data))
    wait(window)
    window.close()

    window = make_window(tmp_path)  # MaskReg closed and opened again
    window.open_folder(str(data))
    wait(window)
    write_settings(window, moving_window_um=0.8)
    window.restart()
    wait(window)
    assert "Redone: the calibration (moving_window_um 1.0 → 0.8)" in window.log_view.toPlainText()
    window.close()

    path = data / CACHE_NAME  # a run file without what the calibration takes, as one saved before
    with np.load(path) as arrays:
        content = {name: arrays[name] for name in arrays.files if not name.startswith(("observations/", "members/"))}
    with open(path, "wb") as f:
        np.savez_compressed(f, **content)
    window = make_window(tmp_path)
    window.open_folder(str(data))
    wait(window)
    assert window.result.observations is None
    write_settings(window, moving_window_um=0.6)
    window.restart()
    wait(window)
    text = window.log_view.toPlainText()
    assert "=== Restarting the analysis of" in text and "Redoing the calibration" not in text
    assert "Images: 9 read from the store, 0 extracted" in text and window.result.settings.moving_window_um == 0.6
    window.close()
