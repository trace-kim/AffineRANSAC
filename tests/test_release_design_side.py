"""MaskReg's pattern contours with the inner side from the design (inner_from_design, D199) and from the images
alone (inner_contours, D200), on a synthetic folder of
four overlapping band images with their .oas clips: what the run does with the setting, nothing about the real
images."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import klayout.db as kdb
import numpy as np
import pytest

from affine_ransac.analysis import Settings, uses_design_side
from affine_ransac.release.analysis import AnalysisFailed, analyse_folder, design_side_text, read_contours
from affine_ransac.release.store import store_for

SIZE, PIXEL = 300, 2.0          # px per side, nm per px
FOV = SIZE * PIXEL              # 600 nm
CENTRES = [(-250.0, 250.0), (250.0, 250.0), (-250.0, -250.0), (250.0, -250.0)]  # 100 nm overlaps
RADIUS, PITCH = 16.0, 40.0      # holes on the left: bands 8 nm wide touch between neighbours
HOLES = [(x, y) for x in np.arange(-540.0, -60.0, PITCH) for y in np.arange(-540.0, 541.0, PITCH)] + \
    [(-20.0, 250.0), (-20.0, -250.0), (330.0, 250.0), (330.0, -300.0)]  # one alone inside each image
BARS = [(40.0, -500.0, 120.0, 600.0), (200.0, -600.0, 280.0, 300.0), (360.0, -100.0, 900.0, -40.0)]  # mask nm, y up
RUN = Settings(pattern="contours", detection="band", dark_contacts=True, min_area_px=5, max_match_nm=20.0,
               inner_from_design=True)


def inside(x, y):
    """The pattern at mask positions (nm, y up): holes (darker inside) and bars (the background's grey)."""
    holes = np.any([(x - cx) ** 2 + (y - cy) ** 2 < RADIUS ** 2 for cx, cy in HOLES], axis=0)
    bars = np.any([(x > x0) & (x < x1) & (y > y0) & (y < y1) for x0, y0, x1, y1 in BARS], axis=0)
    return holes, bars


def write_image(path: Path, centre, seed: int):
    """The image of the field around centre: background 100, holes 60, bars 100, a band (220) 8 nm wide on every
    edge, blurred, with noise; lossless (PNG under the .jpg name is not read: write a real PNG and name it so)."""
    fine = 4
    offsets = ((np.arange(SIZE * fine) + 0.5) / fine - 0.5 - (SIZE - 1) / 2) * PIXEL
    holes, bars = inside(centre[0] + offsets[None, :], centre[1] - offsets[:, None])
    pattern = holes | bars
    near = np.where(pattern, cv2.distanceTransform(pattern.astype(np.uint8), cv2.DIST_L2, 5),
                    cv2.distanceTransform((~pattern).astype(np.uint8), cv2.DIST_L2, 5)) * PIXEL / fine
    grey = np.where(holes, 60.0, 100.0)
    grey[near < 4.0] = 220.0
    image = cv2.resize(grey.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    image = cv2.GaussianBlur(image, (0, 0), 1.0) + np.random.default_rng(seed).normal(0, 3.0, image.shape)
    ok, encoded = cv2.imencode(".png", np.clip(np.round(image), 0, 255).astype(np.uint8))
    encoded.tofile(str(path))


def write_clip(path: Path, centre, around: bool = False, extra_holes=()):
    """The clip of the field around centre, tile-local nm, the shapes cut at the field (layer 1/0, dbu 0.1 nm). around:
    it draws the area around the patterns instead (the field less the shapes). extra_holes: holes (mask nm) the clip
    draws and the image does not have."""
    layout = kdb.Layout()
    layout.dbu = 0.0001
    top = layout.create_cell("TOP")
    shapes = kdb.Region()
    angle = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for cx, cy in HOLES + list(extra_holes):
        ring = np.column_stack([cx - centre[0] + RADIUS * np.cos(angle), cy - centre[1] + RADIUS * np.sin(angle)])
        shapes.insert(kdb.Polygon([kdb.Point(round(x * 10), round(y * 10)) for x, y in ring]))
    for x0, y0, x1, y1 in BARS:
        shapes.insert(kdb.Box(round((x0 - centre[0]) * 10), round((y0 - centre[1]) * 10),
                              round((x1 - centre[0]) * 10), round((y1 - centre[1]) * 10)))
    half = round(FOV / 2 * 10)
    field = kdb.Region(kdb.Box(-half, -half, half, half))
    top.shapes(layout.layer(1, 0)).insert(field - shapes if around else shapes & field)
    layout.write(str(path))


def write_folder(folder: Path, without_clip: int | None = None) -> list:
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for k, centre in enumerate(CENTRES):
        image, clip = folder / f"CD{k:06d}.png", folder / f"SA{k:06d}.oas"
        write_image(image, centre, seed=k)
        write_clip(clip, centre)
        records.append(SimpleNamespace(tile_id=f"T{k}", image_path=image,
                                       oas_path=None if k == without_clip else clip, center_x_nm=centre[0],
                                       center_y_nm=centre[1], fov_x_nm=FOV, fov_y_nm=FOV))
    return records


def run(folder, records, s=RUN, store=None) -> tuple:
    """(the run's result, its log): calibrated where its patterns were compared with the design (D209), else what a
    run that stopped found."""
    lines = []
    try:
        result = analyse_folder(folder, "images", s, records, log=lines.append, store=store)
    except AnalysisFailed as stopped:
        result = stopped.result
    return result, "\n".join(lines)


def contour_count(text: str) -> tuple[int, int]:
    line = next(line for line in text.splitlines() if " closed and " in line and " open contours" in line)
    words = line.split()
    return int(words[2]), int(words[5])


def test_the_run_keeps_one_side_of_every_band_and_says_so(tmp_path):
    records = write_folder(tmp_path)
    both, text_both = run(tmp_path, records, replace(RUN, inner_from_design=False))
    inner, text = run(tmp_path, records)
    assert "Inner side from the design" not in text_both and both.contour_clips == []
    assert "Inner side from the design: only the inside of every pattern is kept" in text
    assert "layer 1/0" in text and "each clip placed up to 100 nm" in text
    assert "Inner side from the design: 4 of 4 images placed on their clip" in text
    assert "the clip draws the area around the patterns in 0 image(s)" in text
    assert "!! Inner side" not in text
    closed_both, open_both = contour_count(text_both)
    closed, opened = contour_count(text)
    assert closed < closed_both and opened < open_both  # the background's outlines left out
    assert inner.settings.layer == 1 and inner.contour_clips == [str(r.oas_path) for r in records]
    assert np.allclose(inner.stitch.corrections - inner.stitch.corrections[0], 0, atol=1.0)  # no stage errors

    loaded = read_contours(inner)  # Load contours: the contours the run kept
    assert len(loaded.start) - 1 == closed + opened


def test_an_image_without_a_clip_keeps_both_sides_and_is_named(tmp_path):
    records = write_folder(tmp_path, without_clip=2)
    result, text = run(tmp_path, records)
    assert "!! Inner side from the design: no .oas clip for 1 image(s), both sides of every band kept there: ['T2']" \
        in text
    assert "3 of 4 images placed on their clip" in text and result.contour_clips[2] == ""


def test_the_store_keeps_the_extraction_with_the_clip_apart_from_the_one_without(tmp_path):
    records = write_folder(tmp_path)
    store = store_for(tmp_path, None, print)
    _, first = run(tmp_path, records, store=store)
    _, again = run(tmp_path, records, store=store)
    _, without = run(tmp_path, records, replace(RUN, inner_from_design=False), store=store)
    assert "Images: 0 read from the store, 4 extracted" in first
    assert "Images: 4 read from the store, 0 extracted" in again
    assert contour_count(again) == contour_count(first)
    assert "Inner side from the design: 4 of 4 images placed on their clip" in again  # its counts stored too
    assert "Images: 0 read from the store, 4 extracted" in without


def test_without_detection_band_the_setting_does_nothing_and_the_log_says_so(tmp_path):
    s = replace(RUN, detection="otsu3")
    assert not uses_design_side(s)
    _, text = run(tmp_path, write_folder(tmp_path), s)
    assert "Inner side from the design: not used, it needs detection band (detection is otsu3)" in text
    assert "placed on their clip" not in text


def test_the_log_names_the_images_that_kept_nothing_or_whose_clip_lies_off_the_band():
    counts = [{"design side: kept": 5, "design side: dropped": 2, "design side: unsure": 0, "design side: reversed": 0,
               "design side: on band": 0.9},
              {"design side: kept": 0, "design side: dropped": 3, "design side: unsure": 1, "design side: reversed": 1,
               "design side: on band": 0.3},
              {"design side: kept": 4, "design side: dropped": 0, "design side: unsure": 0, "design side: reversed": 0,
               "design side: on band": float("nan")}]
    lines = design_side_text(counts, ["A", "B", "C"], 100.0)
    assert lines[0].startswith("Inner side from the design: 2 of 3 images placed on their clip; median share")
    assert "9 regions kept" in lines[0] and "5 left out" in lines[0] and "in 1 image(s)" in lines[0]
    assert lines[1] == ("!! Inner side from the design: the clip has no outline (nothing drawn, or all) in 1 "
                        "image(s), both sides of every band kept there: ['C']")
    assert lines[2] == "!! Inner side from the design: no region kept in 1 image(s): ['B']"
    assert lines[3].startswith("!! Inner side from the design: under half of the clip's outline lies on the white "
                               "band in 1 image(s)") and lines[3].endswith("['B']")


def test_inner_contours_only_needs_no_clip(tmp_path):
    """D200: the inner contours from the images alone, in a run whose images have no .oas clip."""
    records = [SimpleNamespace(**{**vars(r), "oas_path": None}) for r in write_folder(tmp_path)]
    _, text_both = run(tmp_path, records, replace(RUN, inner_from_design=False))
    _, text = run(tmp_path, records, replace(RUN, inner_from_design=False, inner_contours=True))
    assert "Inner contours only: a region with another region inside it is the background" in text
    assert "Inner side from the design" not in text
    few_edges, no_clip = [line for line in text.splitlines() if "!!" in line]
    assert "position is not sure" in few_edges and few_edges.endswith("['T1', 'T3']")  # hardly any in their overlaps
    assert no_clip == "!! Not compared with the design: no image has an .oas clip"  # D207: nothing to compare with
    closed_both, open_both = contour_count(text_both)
    closed, opened = contour_count(text)
    assert closed < closed_both and opened < open_both
