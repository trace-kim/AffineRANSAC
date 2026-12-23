"""MaskReg's pattern contours compared with the design (D207 to D209), on the synthetic folder of
test_release_design_side (four overlapping images of holes and bars with their .oas clips), the pattern moved a known
amount from its design: what the run does, nothing about the real images."""

import json
import os
import re

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
import pytest
from pyqtgraph.Qt import QtWidgets

from affine_ransac.analysis import ALL_AT_ONCE, ONE_BY_ONE, Settings, saved_settings
from affine_ransac.contour_islands import AllAtOnce
from affine_ransac.contour_stitching import ContourChoice
from affine_ransac.io.design import drawn_shapes, load_layout
from affine_ransac.release.analysis import (AnalysisFailed, all_at_once_text, analyse_folder, read_contours,
                                            stitched_clips, tied_text)
from affine_ransac.release.cache import load_cache, save_cache
from affine_ransac.release.views import PLACED_DESIGN, StitchingView
from affine_ransac.step_log import StepLog
from test_contour_stitching import holes, wide_mosaic
from test_release_design_side import CENTRES, FOV, RUN, write_clip, write_image

SHIFT = np.array([2.5, -1.5])  # the pattern on the mask, from its design (nm)
# one contour per edge: the insides of the bands (D200), from the images alone
ON_DESIGN = replace(RUN, inner_from_design=False, inner_contours=True)


def write_folder(folder: Path, without_clip: int | None = None, reversed_tone: bool = False,
                 extra_hole: int | None = None) -> list:
    """The four images and their clips, the pattern SHIFT from its design. extra_hole: that image's clip also draws a
    hole where its image has none (at 450, -400 nm, inside T3 only)."""
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for k, centre in enumerate(CENTRES):
        image, clip = folder / f"CD{k:06d}.png", folder / f"SA{k:06d}.oas"
        write_image(image, np.array(centre) - SHIFT, seed=k)  # the field of the moved pattern around centre
        write_clip(clip, centre, reversed_tone, [(450.0, -400.0)] if k == extra_hole else ())
        records.append(SimpleNamespace(tile_id=f"T{k}", image_path=image,
                                       oas_path=None if k == without_clip else clip, center_x_nm=centre[0],
                                       center_y_nm=centre[1], fov_x_nm=FOV, fov_y_nm=FOV))
    return records


def run(folder, records, s=ON_DESIGN) -> tuple:
    """The run, which ends calibrated: (its result, its log)."""
    lines = []
    result = analyse_folder(folder, "images", s, records, log=lines.append)
    return result, "\n".join(lines)


def stopped_run(folder, records, s=ON_DESIGN) -> tuple:
    """A run that stops: (its AnalysisFailed, its log)."""
    lines = []
    with pytest.raises(AnalysisFailed) as stopped:
        analyse_folder(folder, "images", s, records, log=lines.append)
    return stopped.value, "\n".join(lines)


def other_warnings(text: str) -> list[str]:
    """The log's !! lines but the one that T1 and T3 are not sure of their position: they share hardly any edges with
    the images left of them, and few with each other (D220)."""
    few_edges = re.compile(r"!! 2 image\(s\) whose position is not sure: .* \['T1', 'T3'\]")
    return [line for line in text.split("\n") if "!!" in line and not few_edges.fullmatch(line)]


def test_every_images_design_is_placed_on_its_contours_and_the_log_says_how(tmp_path):
    records = write_folder(tmp_path)
    result, text = run(tmp_path, records)
    assert "Design clips: 4 of 4 images have one (layer 1/0" in text
    assert "The design clips draw the patterns (their edges face as the contours')" in text
    assert "Design clips stitched by their outlines: 4 of 4 placed" in text
    assert "Design placed on the contours: 4 of 4 images, 3 following their neighbours, 1 matched on their own" in text
    # D215: the clips' outlines joined across the clips (the bars and holes cut by a frame go on in the next clip)
    assert re.search(r"Design outlines across the clips: 376 stretches of outline in 4 clips -> 343 outlines of the "
                     r"stitched design. 62 stretches end at a clip's frame: 14 go on in a neighbour's clip, 48 end "
                     r"where no other clip reaches; where two clips draw the same edge, the two lie 0.00 nm apart", text)
    assert "Design comparison time: join the outlines across the clips: " in text
    assert other_warnings(text) == []
    # every pattern (D216): moved as a whole, so each one's shift is its images' offset
    assert re.search(r"Patterns to measure: \d+ units = 290 whole patterns \(no longer than one image, their outline "
                     r"facing both ways along both axes\), \d+ pieces of \d+ longer patterns", text)
    assert re.search(r"Patterns against their design: 290 measured both ways, \d+ across only \(x \d+, y \d+, oblique "
                     r"\d+\), 0 not measured \(their edges face one way only\), 0 with under 6 contour edge points", text)
    x, y = (float(v) for v in re.search(r"less its images' offset x (\S+) ± \S+ nm, y (\S+) ±", text).groups())
    assert abs(x) < 0.1 and abs(y) < 0.1
    across = float(re.search(r"shift across less its images' offset (\S+) ±", text).group(1))
    assert abs(across) < 0.1
    assert re.search(r"Measured from several images: on the same unit, two images' contours lie 0\.\d\d nm apart", text)
    assert "Contour edge points: median" in text and "Corners:" not in text and "Pairs retained: " in text
    assert result.oas_paths == [str(r.oas_path) for r in records] and np.allclose(result.oas_centers, CENTRES)
    assert np.allclose(result.design_stitch.corrections, 0, atol=0.05)  # the clips agree
    assert np.allclose(nominal_offsets(result), SHIFT, atol=0.6)


def test_the_images_are_stitched_all_at_once_or_one_after_the_other_on_request(tmp_path):
    """D220: all at once is the default, one image after the other stays a choice; runs saved before were made so."""
    records = write_folder(tmp_path)
    at_once, text = run(tmp_path, records)
    one_by_one, before = run(tmp_path, records, replace(ON_DESIGN, contour_stitching=ONE_BY_ONE))
    assert "4 of 4 images placed in" in text and " s, all at once (search" in text
    assert "4 of 4 images placed in" in before and " s, one image after the other (search" in before
    for result in (at_once, one_by_one):  # the images were written where the stage says
        assert np.ptp(result.stitch.corrections, axis=0).max() < 1.5
    assert np.ptp(at_once.stitch.corrections[:, 1]) < 0.1
    assert saved_settings({}).contour_stitching == ONE_BY_ONE and Settings().contour_stitching == ALL_AT_ONCE
    with pytest.raises(ValueError, match="contour_stitching must be one of"):
        analyse_folder(tmp_path, "images", replace(ON_DESIGN, contour_stitching="both"), records)


def test_the_log_names_what_placing_all_at_once_is_not_sure_of():
    """D220: !! only for the images whose position is not sure and the overlaps that do not fit in the end."""
    ids, at = ["A", "B", "C", "D"], np.zeros((4, 2))
    sure = [ContourChoice(k, at[k], 900, 0.5, 1, 2) for k in range(4)]
    assert all_at_once_text(AllAtOnce(at, sure, [], []), ids) == []
    several = [ContourChoice(k, at[k], 900, 0.5, 3, 2) for k in range(4)]
    stage, *warnings = all_at_once_text(AllAtOnce(at, several, [1, 3], [(0, 2)]), ids)
    assert stage.startswith("Stitching by contours: for 4 image(s) the edges alone leave several positions open")
    assert [line[:3] for line in warnings] == ["!! ", "!! "]
    assert "2 image(s) whose position is not sure" in warnings[0] and warnings[0].endswith("['B', 'D']")
    assert "1 overlap(s) whose edges do not lie on each other" in warnings[1] and warnings[1].endswith("['A / C']")


def test_the_log_says_how_clearly_the_stage_position_chose_between_tied_positions():
    """One image after the other: after the !! line on the tied images, how far the position taken and the next one
    lie from the stage position, and how far every image moved."""
    choices = [ContourChoice(0, np.array([3.0, 4.0]), 900, 0.5, 2, 2, 45.0),
               ContourChoice(1, np.array([1.0, 0.0]), 900, 0.5, 1, 2),
               ContourChoice(2, np.array([0.0, 20.0]), 900, 0.5, 3, 2, 30.0)]
    warning, detail = tied_text(choices, ["A", "B", "C"])
    assert warning.startswith("!! 2 image(s) where positions apart fit equally well") and warning.endswith("['A', 'C']")
    assert "taken lies a median 12.5 nm from the stage position (largest 20.0)" in detail
    assert "the next one that fits as well a median 37.5 nm (nearest 30.0)" in detail
    assert "the closest call C, 20.0 against 30.0 nm" in detail and detail.endswith("moved a median 5.0 nm from its "
                                                                                    "stage position")
    assert tied_text(choices[1:2], ["A", "B", "C"]) == []


@pytest.mark.parametrize("way", [ALL_AT_ONCE, ONE_BY_ONE])
def test_the_design_clips_are_stitched_the_chosen_way_and_only_those_in_doubt_are_named(way):
    """D220: outlines without noise, each file some nm off and one image without a clip. Equal holes 40 nm apart, the
    clip in the middle nearly half of that off: only then is a clip named, all at once."""
    rng = np.random.default_rng(14)
    errors = rng.uniform(-2, 2, (9, 2))
    s = replace(ON_DESIGN, contour_stitching=way)

    def stitched(outline, errors):  # (how far each clip ended from where it belongs, the log's lines)
        edges, centers, fovs = wide_mosaic(outline, errors, rng, 3, noise=0.0)
        clips = [None if k == 2 else e.moved(-c) for k, (e, c) in enumerate(zip(edges, centers))]
        lines = []
        at = stitched_clips(clips, centers, fovs, [f"T{k}" for k in range(9)], s, 2.0, lines.append, StepLog(),
                            lambda fraction, stage: None)
        return at - errors, "\n".join(lines).split("\n")

    for outline in (holes(rng, 150.0, 40.0), holes(rng, 40.0, 0.0, 12.0)):
        off, (first, *others) = stitched(outline, errors)
        assert np.isnan(off[2]).all() and np.nanmax(np.ptp(np.delete(off, 2, axis=0), axis=0)) < 0.05
        assert first.startswith(f"Design clips stitched by their outlines: 8 of 8 placed, {way} (search 25 nm, ")
        assert [line for line in others if "!!" in line] == []
    errors[4] = 19.0, 0.0
    _, (first, *others) = stitched(holes(rng, 40.0, 0.0, 12.0), errors)
    warnings = [line for line in others if "!!" in line]
    assert len(warnings) == (way == ALL_AT_ONCE)
    assert all("1 design clip(s) whose position is not sure" in line and line.endswith("['T4']") for line in warnings)


def test_the_images_stitched_coarse_to_fine_are_placed_as_by_every_pixel_and_the_log_says_how(tmp_path):
    records, one_by_one = write_folder(tmp_path), replace(ON_DESIGN, contour_stitching=ONE_BY_ONE)
    _, full = run(tmp_path, records, one_by_one)
    _, coarse = run(tmp_path, records, replace(one_by_one, coarse_search_px=4))
    _, at_once = run(tmp_path, records, replace(ON_DESIGN, coarse_search_px=4))
    assert "coarse_search_px 4 not used" in at_once and "searched the ±" not in at_once
    fingerprint = re.compile(r"Placement fingerprint: ([0-9a-f]{8})")
    assert fingerprint.search(full).group(1) == fingerprint.search(coarse).group(1)
    assert re.search(r"Stitching by contours searched the ±\S+ nm window on a 4-pixel grid first, then pixel by pixel "
                     r"near the best positions: \d+ shifts compared on the pixel grid \(each against one placed "
                     r"neighbour\), \d+ searches over the full window \(a pattern repeating within it\)", coarse)
    assert "coarse_grid_cells=" in coarse and "searched the ±" not in full and "coarse_grid_cells" not in full
    assert coarse.count("coarse_grid_cells") == 1  # the design clips' stitching searches every pixel, as before
    with pytest.raises(ValueError, match="coarse_search_px must be >= 1"):
        analyse_folder(tmp_path, "images", replace(ON_DESIGN, coarse_search_px=0), records)


def nominal_offsets(result) -> np.ndarray:
    """Every image's offset SEM − design without the two stitchings' corrections: the pattern's shift on the mask
    (within 0.6 nm: T1 sees y on two holes and the rounded end of a bar alone, whose design end is square; the offset
    only chooses which edges pair)."""
    return result.design_offsets - result.stitch.corrections + result.design_stitch.corrections


def test_the_patterns_measured_are_calibrated_and_the_run_saved(tmp_path):
    """D209, D216, D217: every unit measured an observation per image that saw it (design: its place; SEM: moved by
    its shift, both ways or along its one way); calibrated as contacts are, a unit measured one way only as one value.
    The pattern moved as a whole, so the affine takes it out and little is left, the pieces' values along their way
    too. Saved and opened again, with every image's offset and every unit's way."""
    records = write_folder(tmp_path / "data")
    result, text = run(tmp_path / "data", records)
    measured = re.search(r"(\d+) patterns measured both ways and (\d+) across only: the calibration's points", text)
    one = np.isfinite(result.across[:, 0])
    assert measured and int(measured[1]) == (~one).sum() and int(measured[2]) == one.sum() > 50
    assert len(result.sem_nm) == len(result.members) == len(result.across)
    assert len(result.sem_nm) < len(result.observations.tile)  # a pattern seen by several images: one per image
    assert len(result.sem_nm) > 100 and result.moving is not None
    # The bar at x 40 to 120 nm has its left side 10 nm (5 px) inside the frame of T2, whose contour there lies
    # 1.35 nm off where T3 puts it (measured on this folder; every other side of the bars within 0.01 nm): its pieces,
    # measured from both, take half of that and pull the x fits. Without the pieces the x rms was under 0.2 nm.
    assert (np.sqrt(np.nanmean(result.moving.residuals[~one] ** 2, axis=0)) < 0.3).all()
    across_nm = result.moving.across_nm
    assert np.isnan(across_nm[~one]).all() and np.isfinite(across_nm[one]).all()
    assert np.sqrt(np.mean(across_nm[one] ** 2)) < 0.5
    assert np.isnan(result.moving.residuals[one]).any(axis=1).all()  # never a value along a line
    assert sum(len(p) for p in result.sem_points) == len(result.observations.tile)  # per image, at the stage position
    k = result.observations.tile == 1
    assert np.allclose(result.sem_points[1], result.observations.sem_nm[k] - result.stitch.corrections[1])
    # each design step's time as soon as it is done, and every stage's at the end with the slowest named
    for step in ("read the clips", "stitch the clips", "join the outlines across the clips",
                 "place every image's design", "cut the outlines into units", "measure the units"):
        assert f"Design comparison time: {step}: " in text
    # where reading the clips took its time, step by step, what they hold, the slowest clip and step
    assert re.search(r"Design clips read, one after the other on one thread: find the layer \(every clip opened "
                     r"once\) [\d.]+ s, open the file [\d.]+ s, merge the shapes [\d.]+ s, take their corners "
                     r"[\d.]+ s, make the edge points [\d.]+ s", text)
    kept = re.search(r"their outlines give (\d+) edge points", text)[1]
    assert re.search(rf"Design clips hold: [\d.]+ MiB of files; \d+ shapes drawn, \d+ after merging, \d+ outlines with "
                     rf"\d+ corners; \d+ edge points made along them, {kept} kept inside the fields", text)
    assert re.search(r"Design clips: median [\d.]+ s per clip; slowest T\d [\d.]+ s \(open the file", text)
    assert "Design clips: the machine while they were read: " in text
    assert re.search(r"Design clips read, slowest step: .+ \([\d.]+ s of [\d.]+ s\)", text)
    stages = re.search(r"Pattern contours run time: contour extraction [\d.]+ s, stitching [\d.]+ s, design "
                       r"comparison [\d.]+ s, calibration [\d.]+ s; slowest: (.+)", text)
    assert stages and stages[1] in ("contour extraction", "stitching", "design comparison", "calibration")

    save_cache(result, tmp_path / "user")
    opened, _ = load_cache(tmp_path / "data", tmp_path / "user")
    assert np.array_equal(opened.design_offsets, result.design_offsets) and len(opened.sem_nm) == len(result.sem_nm)
    assert np.array_equal(opened.across, result.across, equal_nan=True)
    assert np.array_equal(opened.observations.across, result.observations.across, equal_nan=True)
    assert np.array_equal(opened.moving.across_nm, across_nm, equal_nan=True)
    assert opened.contour_clips == []  # inner contours from the images alone: no clip kept them


def test_the_ransac_affine_takes_the_pieces_measured_one_way_too(tmp_path):
    """D218: with the RANSAC affine the pieces are values along their way: some are inliers, each within τ along its
    way, and each keeps its value; with the holes they tell every term. (In this folder the stitching places the
    right images about 1.2 nm off the left ones in x, T3 1.0 nm in y too, measured, before any of D215 to D218, where
    the truth is no offset: the affine follows the left images' many holes, and the bars, which the right images
    measure, are outliers that keep their errors.)"""
    from affine_ransac.release.analysis import RANSAC_AFFINE, ransac_text
    records = write_folder(tmp_path)
    result, text = run(tmp_path, records, replace(ON_DESIGN, calibration=RANSAC_AFFINE))
    one = np.isfinite(result.across[:, 0])
    m = result.moving
    assert m.inliers[one].any() and m.inliers[~one].any()
    assert np.isfinite(m.across_nm[one]).all() and np.isnan(m.across_nm[~one]).all()
    assert (np.abs(m.across_nm[one & m.inliers]) < 0.5).all()
    line = next(line for line in text.split("\n") if line.startswith("RANSAC affine ("))
    assert "not measured" not in line and line.endswith(ransac_text(m, result.design_nm, result.across))


def test_terms_the_values_measured_one_way_cannot_tell_are_reported_not_measured():
    """D218: values along x alone tell Tx and Mx; Ty, My, rotation and orthogonality are words, not numbers."""
    from affine_ransac.fitting.moving_window import MovingWindowResult
    from affine_ransac.release.analysis import ransac_text
    design = np.random.default_rng(1).uniform(-5000, 5000, (40, 2))
    across = np.tile([1.0, 0.0], (40, 1))
    m = MovingWindowResult(np.zeros((40, 2)), np.zeros(40, dtype=np.int64), np.zeros(1), np.eye(3)[None],
                           np.zeros((1, 2)), np.array([40]), inliers=np.ones(40, bool), across_nm=np.zeros(40))
    text = ransac_text(m, design, across)
    for name in ("Ty", "My", "rotation", "orthogonality"):
        assert f"{name} not measured" in text
    assert re.search(r"Tx \+0\.000 nm", text) and re.search(r"Mx \+0\.000 ppm \(", text)


def test_a_clip_that_draws_the_area_around_the_patterns_is_told_and_placed_alike(tmp_path):
    records = write_folder(tmp_path, reversed_tone=True)
    result, text = run(tmp_path, records)
    assert "The design clips draw the area around the patterns (their edges face against the contours')" in text
    assert "Design placed on the contours: 4 of 4 images" in text
    assert np.allclose(nominal_offsets(result), SHIFT, atol=0.6)


def test_an_image_without_a_clip_is_named_and_a_folder_without_clips_stops_after_the_stitching_as_before(tmp_path):
    records = write_folder(tmp_path / "one", without_clip=2)
    result, text = run(tmp_path / "one", records)
    assert "Design clips: 3 of 4 images have one" in text
    assert "!! 1 image(s) NOT PLACED on their design: {'T2': 'no design clip'}" in text
    assert np.isnan(result.design_offsets[2]).all() and result.oas_paths[2] == ""
    assert 2 not in result.observations.tile and len(result.sem_points[2]) == 0

    records = [replace_clip(r) for r in write_folder(tmp_path / "none")]
    stopped, text = stopped_run(tmp_path / "none", records)
    assert stopped.stitched_only and "!! Not compared with the design: no image has an .oas clip" in text
    assert "The images are stitched by their contours (Stitching tab)" in str(stopped)
    assert stopped.result.oas_paths == [] and len(stopped.result.design_offsets) == 0


def test_a_pattern_the_image_does_not_have_is_named_and_corners_can_be_left_out(tmp_path):
    """T3's clip draws a hole its image does not have: named with !!. With corner_margin_nm the log says how many
    contour edge points it left out."""
    records = write_folder(tmp_path, extra_hole=3)
    _, text = run(tmp_path, records, replace(ON_DESIGN, corner_margin_nm=10.0))
    assert ("!! 1 image(s) with whole patterns in their field that have no contour (a pattern missing, or not found): "
            "{'T3': 1}") in text
    assert re.search(r"Corners: [1-9]\d* of \d+ contour edge points lie on a design edge within corner_margin_nm 10 nm",
                     text)


def test_a_pattern_no_clip_draws_whole_is_one_point_measured_from_every_image_that_sees_it(tmp_path, monkeypatch):
    """D216: a blob 60 × 160 nm across the seam of T0 and T2 (their overlap is 100 nm), its right part also inside T1
    and T3, its left side along their frame: no clip draws it whole, yet joined it is one whole pattern, measured both
    ways from the four images (its left side, seen by four images and drawn by two clips, counted once), one point of
    the calibration."""
    import test_release_design_side
    monkeypatch.setattr(test_release_design_side, "BARS", test_release_design_side.BARS + [(-50.0, -80.0, 10.0, 80.0)])
    records = write_folder(tmp_path)
    result, text = run(tmp_path, records)
    assert "Patterns to measure: " in text and other_warnings(text) == []
    seam = np.argmin(np.hypot(*(result.design_nm - (-20.0, 0.0)).T))
    assert np.allclose(result.design_nm[seam], (-20.0, 0.0), atol=0.6)
    assert sorted(result.observations.tile[result.members[seam]].tolist()) == [0, 1, 2, 3]
    within = (result.sem_nm[seam] - result.design_nm[seam]) - result.design_offsets.mean(axis=0)
    assert np.abs(within).max() < 0.2


def replace_clip(record):
    record.oas_path = None
    return record


def test_maskreg_shows_a_contour_run_calibrated_saves_it_and_adds_no_contact_size_tab(tmp_path, monkeypatch):
    """D209: the window shows the run's Stitching and Registration tabs and counts its patterns; the Contact size tab
    (it measures contacts) is not added, ticked or not; the run is saved."""
    from affine_ransac.release import app as release_app
    from affine_ransac.release.cache import CACHE_NAME
    from test_release import make_window, wait
    data = tmp_path / "data"
    records = write_folder(data)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    monkeypatch.setattr(release_app, "folder_kind", lambda folder: "images")  # its images are PNG, told by .jpg
    said = []
    for kind in ("critical", "information", "warning", "question"):
        monkeypatch.setattr(QtWidgets.QMessageBox, kind, lambda *args, kind=kind: said.append((kind, args[2])))
    window = make_window(tmp_path)
    window.preferences.setValue("settings", json.dumps({
        "pattern": "contours", "detection": "band", "dark_contacts": True, "min_area_px": 5, "max_match_nm": 20.0,
        "inner_contours": True}))
    window.size_action.setChecked(True)
    window.open_folder(str(data))
    wait(window)
    assert said == []
    tabs = window.centralWidget()
    assert window.failure is None and [tabs.tabText(k) for k in range(tabs.count())] == ["Stitching", "Registration"]
    assert f"4 tiles, {len(window.result.design_nm)} patterns" in window.status.idle.text()
    assert (data / CACHE_NAME).is_file()
    window.size_action.setChecked(False)
    window.size_action.setChecked(True)
    assert tabs.count() == 2
    window.close()


def test_the_registration_tab_shows_each_piece_measured_one_way_in_its_own_map_and_its_arrow_across(tmp_path):
    """D217: a piece of a vertical bar has dx alone, of a horizontal one dy alone: each map draws only the patterns
    that measure its component, its profiles average only those; dr (its map's profiles) takes the patterns measured
    both ways only; the arrow of a piece is its value along its way; the summary counts both kinds; Map data leaves
    blank what is not measured."""
    import io
    from affine_ransac.release.views import RegistrationView
    pg.mkQApp()
    result, _ = run(tmp_path, write_folder(tmp_path))
    view = RegistrationView(result, use_opengl=False)
    view.resize(1400, 800)
    view.show()
    one = np.isfinite(result.across[:, 0])
    on_x = one & (np.abs(result.across[:, 1]) <= 0.01)
    assert on_x.any() and (one & ~on_x).any()
    assert re.search(rf"{(~one).sum()} measured both ways, {one.sum()} across only \(\d+ oblique: arrows only\)",
                     view.summary.text())
    assert np.allclose(view.arrow_nm[on_x], result.moving.across_nm[on_x, None] * result.across[on_x])
    assert np.isnan(view.values_nm[one, 2]).all() and np.isfinite(view.values_nm[~one, 2]).all()
    for k in (0, 1):  # each mean per row drawn over the rows that have its component, never a NaN
        mean, rows = view.map_profiles[k][0].getData()
        assert len(mean) == np.isfinite(view.row_mean[:, k]).sum() > 0 and np.isfinite(mean).all()
    assert np.isnan(view.row_mean[:, :2]).any()  # some rows hold pieces of one kind only
    out = io.StringIO()
    view.write_map_data(out, ",")
    lines = out.getvalue().splitlines()[1:]
    blank = [line.split(",") for line, k in zip(lines, range(len(lines))) if on_x[k]]
    assert all(dx != "" and dy == "" for _, _, dx, dy in blank)
    view.values.setCurrentIndex(1)  # grid average: an arrow for every cell with dx or dy
    assert len(view.arrow_vectors()[0]) > 0 and np.isfinite(view.arrow_vectors()[1]).all()
    view.close()


def test_load_contours_draws_every_clip_where_the_run_placed_it_off_at_start(tmp_path):
    """The Stitching tab's layer Design outlines: offered once the contours are loaded, not ticked; at Stitched each
    clip at its stitched place moved by its image's offset (on the contours), at Nominal at the image's stage
    position."""
    pg.mkQApp()
    result, _ = run(tmp_path, write_folder(tmp_path))
    view = StitchingView(result, use_opengl=False, on_load_contours=lambda: None)
    view.resize(1200, 800)
    view.show()
    assert not view.boxes[PLACED_DESIGN].isEnabled() and PLACED_DESIGN not in view.layers
    view.set_contours(read_contours(result))
    assert view.boxes[PLACED_DESIGN].isEnabled() and not view.boxes[PLACED_DESIGN].isChecked()
    view.plot.vb.setRange(xRange=(-700, 700), yRange=(-700, 700), padding=0)  # every tile in view
    view.update_contours()
    first = drawn_shapes(load_layout(result.oas_paths[0]), 1, 0)[0][0]  # tile 0's first outline, tile-local nm
    x, y = view.layers[PLACED_DESIGN].getData()
    expected = first[0] + result.centers[0] + result.design_stitch.corrections[0] + result.design_offsets[0]
    assert np.allclose((x[0], y[0]), expected - view.origin)
    view.placement.setCurrentIndex(1)  # Nominal (the placement chooser calls update_positions)
    assert view.mode() == "nominal"
    x, y = view.layers[PLACED_DESIGN].getData()
    assert np.allclose((x[0], y[0]), first[0] + result.centers[0] - view.origin)
    view.close()


def test_the_images_are_stitched_the_same_whatever_a_run_computes_on_and_its_log_says_on_what(tmp_path):
    """D214: how many GPUs do the stitching's searches is the PC's choice, not a setting of the run: the same
    stitchings as on the CPU. With a GPU the images are placed on the design all at once, not one after the other
    (D223), so the patterns' errors differ a little, those of few edge points the most. Asked for a GPU where none can
    be used, the run computes on the CPU, as one without, and its log says so."""
    from affine_ransac import contour_compute
    records = write_folder(tmp_path)
    on_cpu, text = run(tmp_path, records)
    assert re.search(r"^Stitching by contours computes on \d+ CPU threads?$", text, re.MULTILINE)
    assert "The design is placed on the contours one image after the other" in text
    lines = []
    asked = analyse_folder(tmp_path, "images", ON_DESIGN, records, log=lines.append, gpus=contour_compute.ALL_GPUS)
    said = [line for line in lines if "Stitching by contours computes on" in line]
    has_gpu = bool(contour_compute.working_gpus(1)[0])  # this PC has a GPU CuPy can use
    if has_gpu:
        assert "its searches of every shift on" in said[0]
        assert "The design is placed on the contours all images at once, their edges paired on the GPU" in lines
        assert [line for line in lines if "!!" in line] == [line for line in text.split("\n") if "!!" in line]
    else:
        assert said[0].startswith("!! ") and "no GPU could be used" in said[0] and "the same placement" in said[0]
    assert len(said) == 1
    np.testing.assert_array_equal(asked.stitch.corrections, on_cpu.stitch.corrections)  # bit for bit
    np.testing.assert_array_equal(asked.design_stitch.corrections, on_cpu.design_stitch.corrections)
    np.testing.assert_array_equal(asked.design_nm, on_cpu.design_nm)  # the same patterns measured
    both = np.isfinite(on_cpu.moving.residuals).all(axis=1)  # the patterns measured both ways
    assert both.sum() > 200 and np.array_equal(both, np.isfinite(asked.moving.residuals).all(axis=1))
    for one, other in ((asked.sem_nm, on_cpu.sem_nm), (asked.moving.residuals[both], on_cpu.moving.residuals[both])):
        apart = np.abs(one - other).max(axis=1)
        assert np.percentile(apart, 90) < 0.005 and apart.max() < 0.1 if has_gpu else apart.max() == 0
    fingerprint = [line for line in text.split("\n") if line.startswith("Placement fingerprint")]
    assert fingerprint and fingerprint == [line for line in lines if line.startswith("Placement fingerprint")]
