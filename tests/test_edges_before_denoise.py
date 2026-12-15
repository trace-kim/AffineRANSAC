"""Pattern contours refined on the image before the denoising (edges_before_denoise, D205), and the denoising median +
non-local means, on synthetic images: they show that the code is wired as intended, nothing about the real images."""

from dataclasses import replace

import cv2
import numpy as np

from affine_ransac.analysis import Settings, any_shape_options
from affine_ransac.features.contact import MEDIAN_NLM, NLM_PATCH_PX, NLM_SEARCH_PX, denoised_image
from affine_ransac.pipeline import find_contours, prepared_image
from affine_ransac.release.contour_dialog import diagnose
from test_noisy_edges import OPTIONS, shapes_image
from test_release_design_side import RUN, run, write_folder

DENOISED = dict(OPTIONS, denoise=MEDIAN_NLM, nlm_h=15.0)


def same(a, b) -> bool:
    return len(a.points) == len(b.points) and all(np.array_equal(p, q) for p, q in zip(a.points, b.points))


def test_median_then_non_local_means_is_the_two_in_turn():
    image = shapes_image()
    expected = cv2.fastNlMeansDenoising(cv2.medianBlur(image, 5), None, h=12.0, templateWindowSize=NLM_PATCH_PX,
                                        searchWindowSize=NLM_SEARCH_PX)
    np.testing.assert_array_equal(denoised_image(image, MEDIAN_NLM, median_px=5, nlm_h=12.0), expected)


def test_the_regions_come_from_the_denoised_image_and_the_edges_from_the_one_before():
    """Detected: the same as without the option; refined: other points, the same as refining on the image not
    denoised; without denoising the option changes nothing."""
    image = shapes_image()
    detected, refined = find_contours(image, **DENOISED)
    before_detected, before = find_contours(image, **DENOISED, edges_before_denoise=True)
    assert same(before_detected, detected) and not same(before, refined)
    assert same(find_contours(image, **OPTIONS, edges_before_denoise=True)[1], find_contours(image, **OPTIONS)[1])

    # Upscaled too: the image before the denoising is upscaled as the denoised one.
    for upscale in (1, 2):
        given = find_contours(image, **DENOISED, upscale=upscale, edges_before_denoise=True)[1]
        prepared = prepared_image(image, denoise=MEDIAN_NLM, nlm_h=15.0)  # as the diagnosis window gives it
        window = find_contours(prepared, **OPTIONS, upscale=upscale, edges_before_denoise=True, undenoised=image)[1]
        assert same(window, given)


def test_the_option_reaches_the_extraction_only_when_it_changes_something_and_the_window_and_run_use_it(tmp_path):
    """Only pattern contours with denoising and a refinement (D193: otherwise the store's keys stay); the diagnosis
    window finds what a run finds; the run says so."""
    s = Settings(pattern="contours", detection="otsu", denoise=MEDIAN_NLM, nlm_h=15.0, min_area_px=5)
    assert "edges_before_denoise" not in any_shape_options(s)
    on = replace(s, edges_before_denoise=True)
    assert any_shape_options(on)["edges_before_denoise"] is True
    for off in (replace(on, denoise="none"), replace(on, refinement="none"), replace(on, pattern="contacts")):
        assert "edges_before_denoise" not in any_shape_options(off)

    image = shapes_image()
    assert same(diagnose(image, on).refined, find_contours(image, **any_shape_options(on))[1])
    assert not same(diagnose(image, on).refined, diagnose(image, s).refined)

    records = write_folder(tmp_path)
    _, text = run(tmp_path, records, replace(RUN, inner_from_design=False, denoise="median",
                                             edges_before_denoise=True))
    assert "Edges before the denoising: the regions are found in the denoised image (median)" in text
