"""The SEM images behind the maps of the Registration, Contact size and L/S CD tabs (docs/SPEC.md D198), on the
synthetic folders of test_release, without a display."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # must be set before Qt starts

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from affine_ransac.analysis import HORIZONTAL_LS, ContactSizes
from affine_ransac.geometry.affine import apply_affine
from affine_ransac.release import app as release_app
from affine_ransac.release.analysis import tile_affines
from affine_ransac.release.horizontal_ls import LINE, SPACE, LineSpaceCD
from affine_ransac.release.views import ContactSizeTab, LineSpaceCDView, RegistrationView, backdrop_items
from affine_ransac.stitching import placement_corrections
from test_analysis import write_image_folder
from test_release import make_window, rotated_run, wait

SIDE = 8  # px of the synthetic display images


def grey_images(r):
    return [(np.full((SIDE, SIDE), 128, np.uint8), (SIDE, SIDE)) for _ in r.centers]


def settle():
    """Long enough for the maps' 50 ms redraw timer."""
    end = QtCore.QDeadlineTimer(200)
    while not end.hasExpired():
        QtWidgets.QApplication.processEvents()


def shown(view):
    view.resize(1400, 900)
    view.show()
    settle()
    return view


def test_the_images_lie_behind_the_registration_maps_where_the_affine_puts_their_contacts(tmp_path):
    """Off at start and disabled until loaded; loaded by another tab, enabled but not ticked. Ticked: every map has
    every tile's image below its colours, at the Stitching tab's Stitched + affine (its stitching shift, then its
    tile's affine: the centre and the top-left corner, image rows downwards), in µm about the map's origin; the colour
    maps are transparent between the contacts and as opaque as Map opacity says. Unticked: hidden, white between the
    contacts and opaque, as before."""
    pg.mkQApp()
    r = rotated_run(tmp_path)
    view = shown(RegistrationView(r, use_opengl=False))
    backdrop = view.backdrop
    assert not backdrop.box.isEnabled() and not backdrop.box.isChecked() and not backdrop.load_button.isEnabled()
    dx_image = view.maps[0][1]
    assert dx_image.image.shape[2] == 3 and (dx_image.image == 255).all(axis=2).any()  # white between the contacts

    view.set_images(grey_images(r), show=False)
    assert backdrop.box.isEnabled() and not backdrop.box.isChecked() and backdrop.items == {}

    backdrop.box.setChecked(True)
    settle()
    affines, shift = tile_affines(r), placement_corrections(r.stitch.corrections, r.design_stitch.corrections)["mean"][0]
    for panel in view.panels:
        items = backdrop.items[panel.map]
        assert len(items) == len(r.centers) and all(item.isVisible() for item in items)
        for k, item in enumerate(items):
            assert item.zValue() < dx_image.zValue()
            half = r.sizes[k] / 2
            for pixel, local in (((SIDE / 2, SIDE / 2), (0.0, 0.0)), ((0.0, SIDE), (-half[0], half[1]))):
                at = item.mapToParent(QtCore.QPointF(*pixel))
                expected = apply_affine(affines[k], (r.centers[k] + shift[k] + local)[None])[0]
                np.testing.assert_allclose([at.x(), at.y()], (expected - view.origin) / 1000, atol=1e-9)
    assert dx_image.image.shape[2] == 4 and (dx_image.image[..., 3] == 0).any()  # transparent between them

    backdrop.opacity.setValue(40)
    settle()
    assert backdrop.opacity_label.text() == "40 %" and dx_image.opacity() == 0.4

    backdrop.box.setChecked(False)
    settle()
    assert not any(item.isVisible() for items in backdrop.items.values() for item in items)
    assert dx_image.opacity() == 1.0 and dx_image.image.shape[2] == 3
    view.close()


def test_a_tile_not_stitched_has_no_image_behind_the_maps(tmp_path):
    """A tile without a stitching position has no place on the maps (its contacts are not measured): no image."""
    r = rotated_run(tmp_path)
    corrections = r.stitch.corrections.copy()
    corrections[1] = np.nan
    r = replace(r, stitch=replace(r.stitch, corrections=corrections))
    pg.mkQApp()
    assert len(backdrop_items(r, grey_images(r), np.zeros(2))) == len(r.centers) - 1


def test_the_contact_size_and_ls_cd_maps_take_the_images_loaded(tmp_path):
    """The Contact size tab keeps the images for every view of maps it makes (a new measurement: not shown); a map
    gets its images when it is first shown with the box ticked. The L/S CD map likewise."""
    pg.mkQApp()
    r = rotated_run(tmp_path)
    sem = np.random.default_rng(0).normal(100, 1, (len(r.design_nm), 3))
    tab = shown(ContactSizeTab(replace(r, contact_sizes=ContactSizes(sem, sem - 1, 0.0)), use_opengl=False))
    tab.set_images(grey_images(r), show=False)
    view = tab.view
    assert view.backdrop.box.isEnabled() and not view.backdrop.box.isChecked()
    view.backdrop.box.setChecked(True)
    settle()
    area, xcd = view.maps[0][0].map, view.maps[1][0].map
    assert set(view.backdrop.items) == {area}  # the Area map only, the one shown
    assert view.maps[0][1].image.shape[2] == 4
    view.show_boxes[1].setChecked(True)
    settle()
    assert set(view.backdrop.items) == {area, xcd} and all(item.isVisible() for item in view.backdrop.items[xcd])

    tab.show_sizes(ContactSizes(sem, sem - 2, 0.0))  # measured again: a new view, the images kept, not shown
    assert tab.view is not view and tab.view.backdrop.box.isEnabled() and not tab.view.backdrop.box.isChecked()
    tab.close()

    band = np.where(np.arange(len(r.design_nm)) % 2, LINE, SPACE)
    cds = LineSpaceCD(np.full((len(band), 3), 40.0), np.full(len(band), 40.0), band)
    ls_run = replace(r, kind="images", settings=replace(r.settings, pattern=HORIZONTAL_LS), line_space_cd=cds)
    tab = shown(ContactSizeTab(ls_run, use_opengl=False))
    assert isinstance(tab.view, LineSpaceCDView)
    tab.set_images(grey_images(r), show=True)
    settle()
    assert len(tab.view.backdrop.items[tab.view.plot]) == len(r.centers) and tab.view.image.image.shape[2] == 4
    tab.close()


def test_the_images_show_in_the_tab_that_loaded_them(tmp_path, monkeypatch):
    """Load SEM images of the Registration tab reads them once for every tab: shown there, the Stitching tab's box
    enabled and not ticked, no tab offering to load them again; the Contact size tab turned on afterwards gets them,
    not shown."""
    records = write_image_folder(tmp_path)
    monkeypatch.setattr(release_app, "image_records", lambda folder: records)
    window = make_window(tmp_path)
    window.preferences.setValue("settings", '{"layer": 1, "datatype": 0, "detection": "otsu"}')
    window.open_folder(str(tmp_path))
    wait(window)
    registration, stitching = window.registration_view, window.stitching_view
    assert registration.backdrop.load_button.isEnabled() and not registration.backdrop.box.isEnabled()
    registration.backdrop.load_button.click()
    assert not registration.backdrop.load_button.isEnabled()  # a job runs
    wait(window)
    assert registration.backdrop.shown() and len(registration.backdrop.items[registration.panels[0].map]) == 4
    assert stitching.images_box.isEnabled() and not stitching.images_box.isChecked()
    assert not stitching.load_button.isEnabled() and not registration.backdrop.load_button.isEnabled()
    assert "(Registration tab, SEM images)" in window.status.idle.text()

    window.size_action.setChecked(True)  # the Contact size tab, turned on after the images were loaded
    assert window.size_tab.images is window.images
    window.close()
