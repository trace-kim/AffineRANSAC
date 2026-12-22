"""The rules for MaskReg's versions and run files (docs/SPEC.md, "Versions and run files", D99).

The first three tests stop a change that would break the rules silently:
- RESULTS: what the release computes on the synthetic folders, per ANALYSIS number (release/analysis.py). If a change
  moves these numbers, the same folder now gives other results: raise ANALYSIS by one, record the new numbers under
  it (print them with  pytest tests/test_release_versions.py -k results -s), add a CHANGELOG.md line. Never edit the
  numbers of an earlier ANALYSIS.
- LAYOUT: what a run file holds, per FORMAT (release/cache.py). If a change alters it and a file saved before can no
  longer be read, raise FORMAT and record the new layout under it; if old files still load (the new entry is
  optional, with a default), add it to the current layout. Either way, add a CHANGELOG.md line.
- EXTRACTIONS: what an image's extraction gives on the synthetic image folder, per EXTRACTION number (release/store.py,
  D193). If a change moves these numbers, the images stored before would no longer be what a run extracts: raise
  EXTRACTION by one (and ANALYSIS: the same folder gives other results), record the new numbers under it (print them
  with  pytest tests/test_release_versions.py -k extraction -s), add a CHANGELOG.md line.
"""

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

from dataclasses import replace

import cv2
import numpy as np
import pytest
from pyqtgraph.Qt import QtWidgets

from affine_ransac import __version__
from affine_ransac.analysis import any_shape_options, tile_options
from affine_ransac.pipeline import process_tile
from affine_ransac.release.analysis import ANALYSIS, DEFAULTS, _edge_tile, analyse_folder
from affine_ransac.release.cache import (BACKUPS, CACHE_NAME, FORMAT, NewerRunFile, load_cache, made_by,
                                         save_cache)
from affine_ransac.release.store import EXTRACTION
from test_analysis import write_contour_folder, write_image_folder
from test_pipeline import ERRORS, FOV, LATTICE, NOMINAL, SIZE, render_tile
from test_release import make_window, wait

# Per ANALYSIS: [contacts, rms dx, rms dy, max |dx|, max |dy|, dx, dy of the first contact, sum |SEM correction| x, y,
# sum |design correction| x, y]; residuals and corrections in nm.
RESULTS = {
    1: {"contour CSV": [2360, 0.097645195, 0.097127712, 0.387878965, 0.376539609, 0.022559669, -0.052001588,
                        8.149617877, 8.95389255, 12.5, 11.5],
        "contour CSV, 3 um window": [2360, 0.09756319, 0.096903189, 0.38584456, 0.384917053, 0.024032299,
                                     -0.05281951, 8.149617877, 8.95389255, 12.5, 11.5],
        "images": [196, 0.054032238, 0.049703496, 0.184937517, 0.140998837, 0.017220172, 0.013214268,
                   6.451748645, 6.84837345, 0.0, 0.0]},
    # 2 (D104): realignment searches offsets of any size and stops when none is clearly best; these folders do not
    # realign, so their numbers are those of 1.
    2: {"contour CSV": [2360, 0.097645195, 0.097127712, 0.387878965, 0.376539609, 0.022559669, -0.052001588,
                        8.149617877, 8.95389255, 12.5, 11.5],
        "contour CSV, 3 um window": [2360, 0.09756319, 0.096903189, 0.38584456, 0.384917053, 0.024032299,
                                     -0.05281951, 8.149617877, 8.95389255, 12.5, 11.5],
        "images": [196, 0.054032238, 0.049703496, 0.184937517, 0.140998837, 0.017220172, 0.013214268,
                   6.451748645, 6.84837345, 0.0, 0.0]},
    # 3 (D105): of the realignment offsets that fit equally (a repeating pattern), the one pairing the most
    # contacts, no stop; these folders do not realign, so their numbers are those of 1.
    3: {"contour CSV": [2360, 0.097645195, 0.097127712, 0.387878965, 0.376539609, 0.022559669, -0.052001588,
                        8.149617877, 8.95389255, 12.5, 11.5],
        "contour CSV, 3 um window": [2360, 0.09756319, 0.096903189, 0.38584456, 0.384917053, 0.024032299,
                                     -0.05281951, 8.149617877, 8.95389255, 12.5, 11.5],
        "images": [196, 0.054032238, 0.049703496, 0.184937517, 0.140998837, 0.017220172, 0.013214268,
                   6.451748645, 6.84837345, 0.0, 0.0]},
    # 4 (D122): edge refinement at the mid-level (half-way between a contact's interior and its band), not the
    # steepest gradient; contour CSV folders have no images, so their numbers are those of 1.
    4: {"contour CSV": [2360, 0.097645195, 0.097127712, 0.387878965, 0.376539609, 0.022559669, -0.052001588,
                        8.149617877, 8.95389255, 12.5, 11.5],
        "contour CSV, 3 um window": [2360, 0.09756319, 0.096903189, 0.38584456, 0.384917053, 0.024032299,
                                     -0.05281951, 8.149617877, 8.95389255, 12.5, 11.5],
        "images": [196, 0.018585826, 0.020004241, 0.046613292, 0.06696727, -0.015755086, -0.001440986,
                   6.441456148, 6.821792166, 0.0, 0.0]},
    # 5 (D124): refinement none (was stitch_refined off) chooses the design tone with the detected centres too;
    # these folders are refined, so their numbers are those of 4.
    5: {"contour CSV": [2360, 0.097645195, 0.097127712, 0.387878965, 0.376539609, 0.022559669, -0.052001588,
                        8.149617877, 8.95389255, 12.5, 11.5],
        "contour CSV, 3 um window": [2360, 0.09756319, 0.096903189, 0.38584456, 0.384917053, 0.024032299,
                                     -0.05281951, 8.149617877, 8.95389255, 12.5, 11.5],
        "images": [196, 0.018585826, 0.020004241, 0.046613292, 0.06696727, -0.015755086, -0.001440986,
                   6.441456148, 6.821792166, 0.0, 0.0]},
    # 6 (D138): image by image places by agreement; these folders are stitched over all overlaps, so their numbers are
    # those of 5.
    6: {"contour CSV": [2360, 0.097645195, 0.097127712, 0.387878965, 0.376539609, 0.022559669, -0.052001588,
                        8.149617877, 8.95389255, 12.5, 11.5],
        "contour CSV, 3 um window": [2360, 0.09756319, 0.096903189, 0.38584456, 0.384917053, 0.024032299,
                                     -0.05281951, 8.149617877, 8.95389255, 12.5, 11.5],
        "images": [196, 0.018585826, 0.020004241, 0.046613292, 0.06696727, -0.015755086, -0.001440986,
                   6.441456148, 6.821792166, 0.0, 0.0]},
    # 7 (D139): image by image pairs its overlaps within a quarter of the contact spacing; these folders are stitched
    # over all overlaps, so their numbers are those of 5.
    7: {"contour CSV": [2360, 0.097645195, 0.097127712, 0.387878965, 0.376539609, 0.022559669, -0.052001588,
                        8.149617877, 8.95389255, 12.5, 11.5],
        "contour CSV, 3 um window": [2360, 0.09756319, 0.096903189, 0.38584456, 0.384917053, 0.024032299,
                                     -0.05281951, 8.149617877, 8.95389255, 12.5, 11.5],
        "images": [196, 0.018585826, 0.020004241, 0.046613292, 0.06696727, -0.015755086, -0.001440986,
                   6.441456148, 6.821792166, 0.0, 0.0]},
    # 8 (D143): the design pairs chosen where the stitching put the images, following the neighbours; these folders'
    # images are stitched where their own design pairs them, so their numbers are those of 7.
    8: {"contour CSV": [2360, 0.097645195, 0.097127712, 0.387878965, 0.376539609, 0.022559669, -0.052001588,
                        8.149617877, 8.95389255, 12.5, 11.5],
        "contour CSV, 3 um window": [2360, 0.09756319, 0.096903189, 0.38584456, 0.384917053, 0.024032299,
                                     -0.05281951, 8.149617877, 8.95389255, 12.5, 11.5],
        "images": [196, 0.018585826, 0.020004241, 0.046613292, 0.06696727, -0.015755086, -0.001440986,
                   6.441456148, 6.821792166, 0.0, 0.0]},
    # 9 (D146): the in-image correction is always the formula (D145), the node map removed; these folders are run
    # without it, so their numbers are those of 8.
    9: {"contour CSV": [2360, 0.097645195, 0.097127712, 0.387878965, 0.376539609, 0.022559669, -0.052001588,
                        8.149617877, 8.95389255, 12.5, 11.5],
        "contour CSV, 3 um window": [2360, 0.09756319, 0.096903189, 0.38584456, 0.384917053, 0.024032299,
                                     -0.05281951, 8.149617877, 8.95389255, 12.5, 11.5],
        "images": [196, 0.018585826, 0.020004241, 0.046613292, 0.06696727, -0.015755086, -0.001440986,
                   6.441456148, 6.821792166, 0.0, 0.0]},
}

# 10 (D171) changes horizontal L/S only. The contact folders retain their analysis 9 reference results.
RESULTS[10] = RESULTS[9]
# 11 (D192): stripes from the measurement order, windows along the direction of travel per group of stripes side by
# side, sparse windows skipped. These folders are vertical stripes in one group, measured each upward (contours) and
# each downward (images): their stripes and windows are those of 10, and so are their numbers.
RESULTS[11] = RESULTS[10]
# 12 (D214): the stitching by contours sums its searches in whole numbers (pattern-contours runs only). These folders
# are contacts, stitched by their contacts: their numbers are those of 11.
RESULTS[12] = RESULTS[11]
# 13 (D216): pattern contours measured once from every image that sees them, in pieces where long (pattern-contours
# runs only). These folders are contacts: their numbers are those of 12.
RESULTS[13] = RESULTS[12]
# 14 (D217): pattern contours measured one way only calibrated as one value each (pattern-contours runs only). These
# folders are contacts: their numbers are those of 13.
RESULTS[14] = RESULTS[13]
# 15 (D218): the RANSAC affine takes pattern contours measured one way only (pattern-contours runs only). These folders
# are contacts: their numbers are those of 14.
RESULTS[15] = RESULTS[14]
# 16 (D220): the images stitched by their contours all at once (pattern-contours runs only). These folders are
# contacts: their numbers are those of 15.
RESULTS[16] = RESULTS[15]
# 17 (D220): the design clips stitched by their outlines all at once too (pattern-contours runs only). These folders are
# contacts: their numbers are those of 16.
RESULTS[17] = RESULTS[16]
# 18 (D221): the stitching by contours one after the other, and an image on its design clip, no longer lose the right
# place to the pixel grid (pattern-contours runs only). These folders are contacts: their numbers are those of 17.
RESULTS[18] = RESULTS[17]
# 19 (D223): with a GPU, pattern contours are placed on the design all images at once (pattern-contours runs only).
# These folders are contacts: their numbers are those of 18.
RESULTS[19] = RESULTS[18]

# Per FORMAT: the arrays (without the optional contact_sizes/* and intrafield/*, D141) and the info keys of a run file.
STITCH = ["corrections", "pairs/box", "pairs/center", "pairs/ia/data", "pairs/ia/lengths", "pairs/ib/data",
          "pairs/ib/lengths", "pairs/ij", "pairs/inliers/data", "pairs/inliers/lengths", "pairs/residuals/data",
          "pairs/residuals/lengths", "pairs/rotation", "pairs/shift", "rejected/box", "rejected/counts",
          "rejected/failed", "rejected/ij"]
LAYOUT = {
    # D192 added the optional stripe_direction, group, moving/direction, moving/group and moving/skipped; D193 the
    # optional observations/* and members/* (what the calibration takes, to redo it alone); D195 the optional
    # moving/inliers (those of the RANSAC affine; empty for the moving window); D209 the optional design_offsets (a
    # pattern-contours run's; this contour CSV run has none); D196 the optional pins in the info; D217 the optional
    # moving/across_nm and observations/across (empty but in a pattern-contours run) and across (a pattern-contours
    # run's only)
    3: {"arrays": sorted(["centers", "design_nm", "design_points/data", "design_points/lengths", "group", "info",
                          "members/data", "members/lengths",
                          "moving/across_nm", "moving/centres_nm", "moving/counts", "moving/direction", "moving/group", "moving/inliers",
                          "moving/models",
                          "moving/references", "moving/residuals", "moving/skipped",
                          "moving/stripe", "moving/window", "oas_centers",
                          "observations/across", "observations/design_nm", "observations/sem_nm",
                          "observations/tile",
                          "sem_nm", "sem_points/data", "sem_points/lengths", "sizes",
                          "slipped", "stripe", "stripe_direction"] + [f"stitch/{name}" for name in STITCH] + [f"design_stitch/{name}" for name in STITCH]),
        "info": ["analysis", "areas", "folder", "format", "image_paths", "kind", "log", "oas_paths", "pins", "saved",
                 "settings", "tile_ids", "version"]},
}


def fingerprint(result) -> list[float]:
    r = result.moving.residuals
    return [len(result.design_nm), *np.sqrt(np.mean(r ** 2, axis=0)), *np.abs(r).max(axis=0), *r[0],
            *np.nansum(np.abs(result.stitch.corrections), axis=0),
            *np.nansum(np.abs(result.design_stitch.corrections), axis=0)]


def write_lossless_image_folder(folder):
    """The synthetic image folder of test_analysis with its tiles saved as PNG: JPEG encoders differ between OpenCV
    builds, PNG is exact."""
    records = write_image_folder(folder)
    for k, (record, nominal, error) in enumerate(zip(records, NOMINAL, ERRORS)):
        record.image_path = folder / f"{k}.png"
        cv2.imencode(".png", render_tile(LATTICE, nominal + error, FOV, SIZE, seed=k))[1].tofile(str(record.image_path))
    return records


def analyse_contours(folder, settings=DEFAULTS):
    """The synthetic contour folder of test_analysis, analysed (by default with the release's defaults)."""
    write_contour_folder(folder)
    with pytest.warns(UserWarning):
        return analyse_folder(folder, "contour CSV", settings, log=lambda line: None)


def test_the_results_are_those_recorded_for_their_analysis_number(tmp_path):
    for name in ("contours", "short window", "images"):
        (tmp_path / name).mkdir()
    found = {"contour CSV": fingerprint(analyse_contours(tmp_path / "contours")),
             # the field fits in one window of the default height: a short one makes the window move
             "contour CSV, 3 um window": fingerprint(analyse_contours(
                 tmp_path / "short window", replace(DEFAULTS, moving_window_um=3.0, moving_step_um=1.0))),
             "images": fingerprint(analyse_folder(tmp_path / "images", "images",
                                                  replace(DEFAULTS, detection="otsu"),  # the tiles have no bright band
                                                  write_lossless_image_folder(tmp_path / "images"),
                                                  log=lambda line: None))}
    print({kind: [round(float(v), 9) for v in values] for kind, values in found.items()})
    assert ANALYSIS in RESULTS, f"record the results of analysis {ANALYSIS} in RESULTS"
    for kind, expected in RESULTS[ANALYSIS].items():
        assert found[kind] == pytest.approx(expected, abs=1e-6), (
            f"{kind}: the results changed. If that is intended, raise ANALYSIS (release/analysis.py) to "
            f"{ANALYSIS + 1}, record these numbers under it and add a CHANGELOG.md line")


def test_a_run_file_holds_the_layout_recorded_for_its_format(tmp_path):
    path = save_cache(analyse_contours(tmp_path), tmp_path / "user")
    with np.load(path) as arrays:
        found = {"arrays": sorted(arrays.files), "info": sorted(json.loads(str(arrays["info"])))}
    assert FORMAT in LAYOUT, f"record the layout of format {FORMAT} in LAYOUT"
    assert found == LAYOUT[FORMAT], (
        "The run file's layout changed. If a file saved before can no longer be read, raise FORMAT "
        "(release/cache.py) and record this layout under it; if old files still load, add the change to the current "
        "layout. Either way, add a CHANGELOG.md line")


# Per EXTRACTION: per tile of the synthetic image folder (PNG; contacts, release defaults with Otsu) [detected
# contacts, refined contacts, outline points detected, refined, sum of the refined centres x, y (px), design contacts];
# then the contours of tile 0 (pattern contours) [edge points, closed, open contours, sum of the edge points x, y (nm)].
EXTRACTIONS = {
    1: [49, 49, 3626, 3626, 12479.390951053, 12492.876509778, 49,
        56, 56, 4032, 4032, 14430.681072598, 13809.646917058, 56,
        56, 56, 4032, 4032, 13692.055952248, 14369.417045397, 56,
        64, 64, 4608, 4608, 15577.254944879, 15577.110620753, 64,
        4672, 49, 32, 5594.728671963, -2439.957154618]}


def extraction_fingerprint(folder) -> list[float]:
    records = write_lossless_image_folder(folder)
    s = replace(DEFAULTS, layer=1, datatype=0, detection="otsu")
    found = []
    for r in records:
        tile = process_tile(r.image_path, r.oas_path, (r.center_x_nm, r.center_y_nm), (r.fov_x_nm, r.fov_y_nm),
                            (s.layer, s.datatype), **tile_options(s))
        found += [len(tile.otsu.centers), len(tile.refined.centers), sum(len(c) for c in tile.otsu.contours),
                  sum(len(c) for c in tile.refined.contours), *tile.refined.centers.sum(axis=0),
                  len(tile.design.centers)]
    points, closed, opened, _ = _edge_tile(str(records[0].image_path), (records[0].fov_x_nm, records[0].fov_y_nm),
                                           any_shape_options(s))
    return found + [len(points.xy), closed, opened, *points.xy.sum(axis=0)]


def test_the_extraction_is_that_recorded_for_its_extraction_number(tmp_path):
    found = extraction_fingerprint(tmp_path)
    print([round(float(v), 9) for v in found])
    assert EXTRACTION in EXTRACTIONS, f"record the extraction of EXTRACTION {EXTRACTION} in EXTRACTIONS"
    assert found == pytest.approx(EXTRACTIONS[EXTRACTION], abs=1e-6), (
        f"The extraction changed, so the images stored before are not what a run now extracts. If that is intended, "
        f"raise EXTRACTION (release/store.py) to {EXTRACTION + 1} and ANALYSIS (release/analysis.py), record these "
        f"numbers under the new EXTRACTION and add a CHANGELOG.md line")


def rewrite_info(path, **changes):
    """Edit a saved run's info, as if another MaskReg had written it; None removes a key."""
    with np.load(path) as arrays:
        content = {name: arrays[name] for name in arrays.files}
    info = json.loads(str(content["info"]))
    info.update(changes)
    content["info"] = np.array(json.dumps({key: value for key, value in info.items() if value is not None}))
    with open(path, "wb") as f:
        np.savez_compressed(f, **content)


def test_opening_checks_the_format_and_the_analysis_of_a_saved_run(tmp_path):
    data, user = tmp_path / "data", tmp_path / "user"
    data.mkdir()
    path = save_cache(analyse_contours(data), user)
    run, _ = load_cache(data, user)
    assert (run.version, run.analysis) == (__version__, ANALYSIS)

    lines = []
    rewrite_info(path, version=None, analysis=None)  # saved before versions were
    run, _ = load_cache(data, user, lines.append)
    assert (run.version, run.analysis, made_by(run.version)) == ("", 0, "MaskReg before 1.0.0") and lines == []

    rewrite_info(path, format=FORMAT - 1)  # older format: not read, analysed again
    assert load_cache(data, user, lines.append) is None and "older file format" in lines[-1]

    rewrite_info(path, format=FORMAT + 1, version="9.0.0")  # newer format: never replaced silently
    with pytest.raises(NewerRunFile, match="made by MaskReg 9.0.0, in a newer file format"):
        load_cache(data, user, lines.append)

    path.write_bytes(b"damaged")  # e.g. an interrupted copy
    assert load_cache(data, user, lines.append) is None and "cannot be read" in lines[-1]


def test_a_run_saved_before_a_setting_existed_says_what_it_did(tmp_path):
    # Runs saved before D122 refined their edges at the steepest gradient and have no `refinement`: they read as
    # that, not as today's default, so that what is shown (and Load contours) matches how they were made.
    data, user = tmp_path / "data", tmp_path / "user"
    data.mkdir()
    path = save_cache(analyse_contours(data), user)
    assert load_cache(data, user)[0].settings.refinement == DEFAULTS.refinement == "mid-level"

    with np.load(path) as arrays:
        settings = json.loads(str(arrays["info"]))["settings"]
    rewrite_info(path, settings={name: value for name, value in settings.items() if name != "refinement"})
    assert load_cache(data, user)[0].settings.refinement == "steepest gradient"
    # until D124 the centres without refinement were a check box, stitch_refined: unticked reads as refinement none
    rewrite_info(path, settings={**settings, "stitch_refined": False})
    assert load_cache(data, user)[0].settings.refinement == "none"
    rewrite_info(path, settings={**settings, "stitch_refined": True})
    assert load_cache(data, user)[0].settings.refinement == "mid-level"
    # until D146 the in-image correction could be a node map: its settings are gone, a run that has them still opens
    rewrite_info(path, settings={**settings, "intrafield_nodes": 9, "in_image_model": "nodes"})
    assert load_cache(data, user)[0].settings.in_image_order == 3


def test_a_run_file_without_an_optional_array_added_since_still_opens(tmp_path):
    # moving/stripe (D123) was added to format 3: a file saved before has none and opens with an empty one. So do
    # the stripes' directions, the tiles' groups and the windows' directions, groups and skips (D192): along y; and
    # the RANSAC affine's inliers (D195): none, the moving window's.
    data, user = tmp_path / "data", tmp_path / "user"
    data.mkdir()
    saved = analyse_contours(data)
    path = save_cache(saved, user)
    run, _ = load_cache(data, user)  # with them: as saved
    np.testing.assert_array_equal(run.stripe_direction, saved.stripe_direction)
    np.testing.assert_array_equal(run.group, saved.group)
    np.testing.assert_array_equal(run.moving.direction, saved.moving.direction)
    assert run.stripe_direction.tolist() == [[0.0, 1.0]] * 2 and run.group.tolist() == [0] * 6
    added = ("moving/stripe", "stripe_direction", "group", "moving/direction", "moving/group", "moving/skipped",
             "moving/inliers")
    with np.load(path) as arrays:
        content = {name: arrays[name] for name in arrays.files if name not in added}
    with open(path, "wb") as f:
        np.savez_compressed(f, **content)

    run, _ = load_cache(data, user)
    assert run.moving.stripe.size == 0 and len(run.moving.residuals) == len(run.design_nm)
    assert run.stripe_direction.shape == (0, 2) and run.group.size == 0
    assert run.moving.direction.shape == (0, 2) and run.moving.group.size == 0 and run.moving.skipped.size == 0
    assert run.moving.inliers.size == 0


def test_an_outdated_run_is_shown_flagged_and_analysed_again_if_the_user_agrees(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    save_cache(replace(analyse_contours(data), analysis=ANALYSIS - 1, version="0.9.0"), str(tmp_path / "user cache"))
    asked, answers = [], [QtWidgets.QMessageBox.StandardButton.No, QtWidgets.QMessageBox.StandardButton.Yes]
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda parent, title, text: asked.append(text) or answers.pop(0))
    window = make_window(tmp_path)

    window.open_folder(str(data))  # shown as it is, flagged; the user says no
    wait(window)
    assert window.result.version == "0.9.0" and "OUTDATED: made by MaskReg 0.9.0" in window.status.idle.text()
    assert len(asked) == 1 and "made by MaskReg 0.9.0" in asked[0]

    window.open_folder(str(data))  # asked again; yes: analysed again (wait covers the restart), old run kept as a backup
    wait(window)
    assert len(asked) == 2 and window.result.analysis == ANALYSIS and "OUTDATED" not in window.status.idle.text()
    assert len(list((data / BACKUPS).iterdir())) == 1 and load_cache(data, tmp_path / "user cache")[0].version == __version__


def test_a_run_of_a_newer_format_is_not_opened_nor_replaced(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    path = save_cache(analyse_contours(data), str(tmp_path / "user cache"))
    rewrite_info(path, format=FORMAT + 1, version="9.0.0")
    before = path.read_bytes()
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda parent, title, text: shown.append(text))
    window = make_window(tmp_path)

    window.open_folder(str(data))
    wait(window)
    assert window.result is None and shown[0].startswith("The saved analysis of this folder was made by MaskReg 9.0.0")
    assert path.read_bytes() == before and window.actions["restart"].isEnabled()  # the user may still restart
    assert (data / CACHE_NAME) == path
