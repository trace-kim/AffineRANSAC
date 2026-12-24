"""Autosaved analysis of a folder (docs/SPEC.md D77): one .npz of plain arrays (results_file's layout helpers,
loaded with allow_pickle=False), written after every run and opened instead of a new run when the folder is
opened again. A test run on part of the folder (D194) is never written.

The contact sizes, once measured (Contact size tab), are optional arrays: a file without them loads with none. So
are the SEM overlaps the stitching got wrong (`slipped`: paired one row off, D109, or not lining up, D137): a file
saved before loads with None (not known); and the in-image map of a run that removed it (D141): a file without it
loads with None (not removed); and the CDs of a horizontal L/S run (D182): a file without them loads with None;
and the areas the user drew (D190), in the info: a file without them loads with none; and the stripes' directions
and every tile's group of stripes side by side (D192), with the moving windows' directions, groups and skipped
windows: a file without them loads with none (every stripe and window along y); and what the calibration takes (D193:
the observations and which of them each contact merges), so that a change of the calibration's parameters redoes the
calibration alone: a file without them loads with None (such a run restarts from the store); and the inliers of a
run calibrated by the RANSAC affine (D195, moving/inliers, empty for the moving window): a file without them loads with
none. The calibration itself is a setting: a file without it loads as the moving window. And the pins, the images
aligned by hand (D196), in the info: a file without them loads with none.
The tiles kept to measure them are not saved (the images are large).

Where: CACHE_NAME in the data folder; if that cannot be written (read-only share), the same file under the
user's own cache folder, named after the data folder's path. Loading tries both, data folder first.

Backups (D98): a new run moves the run it replaces into the BACKUPS folder next to it, named by when that run was
saved; the newest KEEP_BACKUPS are kept. A file is written as <name>.part first and renamed when complete, so a
failed save leaves the previous run in place.

A run file can also be opened by itself, wherever it lies (D227, load_run_file): one the agent command wrote (D154), or
a backup. What is added to such a run is saved back into that file, never as the folder's saved run.

Versions (D99): every run file holds the MaskReg version and the ANALYSIS number that made it. Opening checks its
FORMAT: an older one (or a damaged file) cannot be read, so the folder is analysed again (the old file becomes a
backup); a newer one raises NewerRunFile, so it is never replaced unless the user restarts the analysis. A run of
another ANALYSIS is shown, and the window flags it.
"""

import contextlib
import json
import os
import re
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from affine_ransac import __version__
from affine_ransac.analysis import ContactSizes, saved_settings, uses_design_side
from affine_ransac.fitting.moving_window import MovingWindowResult
from affine_ransac.intrafield import IntrafieldMap
from affine_ransac.release.analysis import Observations, ReleaseResult
from affine_ransac.release.areas import areas_from_list, areas_to_list
from affine_ransac.release.horizontal_ls import LineSpaceCD
from affine_ransac.release.pins import pins_from_list, pins_to_list
from affine_ransac.release.store import folder_key
from affine_ransac.results_file import _get_fields, _get_parts, _get_stitch, _put_fields, _put_parts, _put_stitch

CACHE_NAME = "MaskReg_analysis.npz"
# Raised by one whenever a file saved before can no longer be read (tests/test_release_versions.py holds the
# layout of each number). 2: the stripe of each tile (D89); 3: the .oas paths and positions (D93).
FORMAT = 3
BACKUPS = "MaskReg_backups"  # folder of the earlier runs, next to the saved run
KEEP_BACKUPS = 5
MAX_NAMES = 20  # arrays named in the log for a file that is no run file (load_run_file)
MARKUP = re.compile(r"<[A-Za-z/!?]")  # an HTML tag, not a name like "x < 10" (load_run_file)


class NewerRunFile(Exception):
    """The saved run was written by a newer MaskReg, in a file format this one cannot read."""


def made_by(version: str) -> str:
    """Who made a run, for messages: 'MaskReg 1.2.0', or for runs saved before versions were: 'MaskReg before 1.0.0'."""
    return f"MaskReg {version}" if version else "MaskReg before 1.0.0"


def cache_paths(folder, user_cache_dir) -> list[Path]:
    """Where the cache of `folder` is looked for and written, in that order."""
    return [Path(folder) / CACHE_NAME, Path(user_cache_dir) / f"{folder_key(folder)}_{CACHE_NAME}"]


def run_arrays(result: ReleaseResult) -> dict:
    """The plain arrays of a run file (FORMAT)."""
    arrays = {"centers": result.centers, "sizes": result.sizes, "stripe": result.stripe, "sem_nm": result.sem_nm, "design_nm": result.design_nm,
              "oas_centers": result.oas_centers}
    if result.slipped is not None:  # a run made before D109 has none: it stays unknown
        arrays["slipped"] = np.array(result.slipped, dtype=np.int64).reshape(-1, 2)
    if len(result.stripe_direction):  # optional (D192): a run made before has none, its stripes along y
        arrays["stripe_direction"] = result.stripe_direction
    if len(result.group):  # optional (D192): not known in a run made before, nor for horizontal L/S
        arrays["group"] = result.group
    _put_parts(arrays, "sem_points", result.sem_points, np.empty((0, 2)))
    _put_parts(arrays, "design_points", result.design_points, np.empty((0, 2)))
    _put_stitch(arrays, "stitch", result.stitch)
    _put_stitch(arrays, "design_stitch", result.design_stitch)
    _put_fields(arrays, "moving", result.moving)
    if result.intrafield is not None:
        _put_fields(arrays, "intrafield", result.intrafield)
    if result.contact_sizes is not None:
        arrays["contact_sizes/sem"] = result.contact_sizes.sem
        arrays["contact_sizes/design"] = result.contact_sizes.design
        arrays["contact_sizes/roi_width_nm"] = np.asarray(result.contact_sizes.roi_width_nm)
    if result.line_space_cd is not None:  # optional: a horizontal L/S run since D182
        _put_fields(arrays, "line_space_cd", result.line_space_cd)
    if result.observations is not None:  # optional (D193): what the calibration takes, to redo it alone
        _put_fields(arrays, "observations", result.observations)
        _put_parts(arrays, "members", result.members, np.empty(0, dtype=np.int64))
    if len(result.design_offsets):  # optional (D209): a pattern-contours run's offset of every image from its design
        arrays["design_offsets"] = result.design_offsets
    if len(result.across):  # optional (D217): a pattern-contours run's one way each contact is measured (NaN: both)
        arrays["across"] = result.across
    info = {"format": FORMAT, "version": result.version, "analysis": result.analysis,
            "saved": time.strftime("%Y-%m-%d %H:%M"), "folder": result.folder, "kind": result.kind,
            "settings": asdict(result.settings), "tile_ids": result.tile_ids, "image_paths": result.image_paths,
            "oas_paths": result.oas_paths,
            "log": result.log, "areas": areas_to_list(result.areas),  # areas: optional (D190), none if missing
            "pins": pins_to_list(result.pins)}  # pins: optional (D196), none if missing
    arrays["info"] = np.array(json.dumps(info))
    return arrays


def write_run(arrays: dict, path: Path, backup: bool = False, log=lambda text: None):
    """Write a run file: as <name>.part first, renamed when complete. backup: the file it replaces is kept (back_up)."""
    part = path.with_name(path.name + ".part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(part, "wb") as f:  # a file object: np.savez would add .npz to a name without it
            np.savez_compressed(f, **arrays)
        if backup and path.is_file():
            log(f"Previous run kept as {back_up(path)}")
        os.replace(part, path)
    except OSError:
        with contextlib.suppress(OSError):
            part.unlink(missing_ok=True)
        raise


def save_cache(result: ReleaseResult, user_cache_dir, backup: bool = True, log=lambda text: None) -> Path:
    """Write the result to the first cache path that can be written; returns it. backup: the result is a new run,
    so the run it replaces is kept as a backup; False: the same run saved again (e.g. with its contact sizes).
    A run opened from a file of its own (D227) is written to that file only, never as the folder's saved run.
    A test run on part of the folder (D194) and a run made again from an opened run file are never written: ValueError."""
    if result.part_of or result.unsaved:
        raise ValueError("A test run, or a run made again from a run file, is never saved as the folder's run")
    arrays, errors = run_arrays(result), []
    for path in [Path(result.run_file)] if result.run_file else cache_paths(result.folder, user_cache_dir):
        try:
            write_run(arrays, path, backup, log)
            return path
        except OSError as error:
            errors.append(f"{path}: {error}")
    raise OSError("The analysis could not be saved: " + "; ".join(errors))


def back_up(path: Path) -> Path:
    """Move the saved run `path` into the BACKUPS folder next to it, named by when it was saved; delete all but the
    newest KEEP_BACKUPS there. Returns where it went."""
    folder = path.parent / BACKUPS
    folder.mkdir(exist_ok=True)
    saved = path.stat().st_mtime
    # A backup saved in the same second already: take the next free second, so the names stay in saving order.
    while (target := folder / f"{path.stem}_{time.strftime('%Y%m%d-%H%M%S', time.localtime(saved))}.npz").exists():
        saved += 1
    os.replace(path, target)
    for old in sorted(folder.glob(f"{path.stem}_*.npz"))[:-KEEP_BACKUPS]:
        old.unlink()
    return target


def load_cache(folder, user_cache_dir, log=lambda text: None) -> tuple[ReleaseResult, str] | None:
    """The saved analysis of `folder` and when it was saved, or None if there is none this MaskReg can read (an
    older format, or a damaged file: logged). A file of a newer format raises NewerRunFile."""
    for path in cache_paths(folder, user_cache_dir):
        if path.is_file():
            try:
                return read_run(path, folder, log)
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
                log(f"!! The saved analysis {path} cannot be read ({type(error).__name__}: {error}): analysing again "
                    f"(the file is kept as a backup)")
                return None
    return None


def load_run_file(path, log=lambda text: None) -> tuple[ReleaseResult, str]:
    """A run file opened by itself (D227), e.g. one the agent command wrote or a backup: the run, marked with the file it
    came from (run_file), and when it was saved. Its data folder is the one named in it. A file that is no run file
    this MaskReg can read raises ValueError, in words; what it holds instead is logged."""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as arrays:
            names = arrays.files
    except (ValueError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"{path.name} cannot be read: it is damaged or not an .npz file.") from error
    if not {"info", "sem_nm", "moving/residuals"} <= set(names):  # a store file or the research app's results, too
        log(f"!! {path.name} is not a MaskReg run file. It holds {len(names)} arrays: {', '.join(names[:MAX_NAMES])}")
        raise ValueError(f"{path.name} is not a MaskReg run file. The log lists what it holds.")
    try:
        with np.load(path, allow_pickle=False) as arrays:
            told = {name: value for name, value in json.loads(str(arrays["info"])).items() if name != "log"}
        if MARKUP.search(json.dumps(told)):  # the window would show it as formatted text, and load what it links to
            raise ValueError(f"{path.name} holds formatting code in its names, so it is not opened.")
        read = read_run(path, None, lambda text: None)
    except KeyError as error:
        raise ValueError(f"{path.name} is not a complete MaskReg run file. Missing: {error.args[0]}") from error
    if read is None:
        raise ValueError(f"{path.name} was saved in an older file format that this MaskReg cannot read.")
    read[0].run_file = str(path)
    return read


def read_run(path: Path, folder, log) -> tuple[ReleaseResult, str] | None:
    """One saved run (load_cache), with its version and ANALYSIS number. folder: where the data is now (None: where
    it was when the run was saved)."""
    with np.load(path, allow_pickle=False) as arrays:
        info = json.loads(str(arrays["info"]))
        made, file_format = made_by(info.get("version", "")), info.get("format", 0)
        if file_format > FORMAT:
            raise NewerRunFile(f"The saved analysis of this folder was made by {made}, in a newer file format "
                               f"({file_format}) than MaskReg {__version__} reads ({FORMAT}). Update MaskReg to open "
                               f"it, or restart the analysis (the newer run is then kept as a backup).")
        if file_format < FORMAT:
            log(f"!! The saved analysis was made by {made}, in an older file format ({file_format}) that this MaskReg "
                f"cannot read: analysing again (the old file is kept as a backup)")
            return None
        settings = saved_settings(info["settings"])  # settings added since: what runs did before them
        sizes = None
        if "contact_sizes/sem" in arrays:
            sizes = ContactSizes(arrays["contact_sizes/sem"], arrays["contact_sizes/design"],
                                 arrays["contact_sizes/roi_width_nm"].item())
        result = ReleaseResult(
            folder=str(info["folder"] if folder is None else folder), kind=info["kind"], settings=settings, tile_ids=info["tile_ids"],
            centers=arrays["centers"], sizes=arrays["sizes"],
            stripe=arrays["stripe"], sem_points=_get_parts(arrays, "sem_points"),
            design_points=_get_parts(arrays, "design_points"), stitch=_get_stitch(arrays, "stitch"),
            design_stitch=_get_stitch(arrays, "design_stitch"), sem_nm=arrays["sem_nm"],
            design_nm=arrays["design_nm"], moving=_get_fields(arrays, "moving", MovingWindowResult),
            image_paths=info["image_paths"], log=info["log"], oas_paths=info["oas_paths"],
            oas_centers=arrays["oas_centers"], contact_sizes=sizes,
            version=info.get("version", ""), analysis=info.get("analysis", 0),
            slipped=[(int(i), int(j)) for i, j in arrays["slipped"]] if "slipped" in arrays else None,
            intrafield=_get_fields(arrays, "intrafield", IntrafieldMap) if "intrafield/shift_nm" in arrays else None,
            line_space_cd=(_get_fields(arrays, "line_space_cd", LineSpaceCD) if "line_space_cd/sem" in arrays
                           else None),
            areas=areas_from_list(info.get("areas", [])), pins=pins_from_list(info.get("pins", [])),
            stripe_direction=arrays["stripe_direction"] if "stripe_direction" in arrays else np.zeros((0, 2)),
            group=arrays["group"] if "group" in arrays else np.zeros(0, dtype=np.int64),
            observations=(_get_fields(arrays, "observations", Observations) if "observations/tile" in arrays
                          else None),
            members=_get_parts(arrays, "members") if "members/lengths" in arrays else None,
            # pattern contours (D209): every image's offset from its design; with the inner side from the design,
            # the clips the contours were kept by (Load contours reads those), the run's own
            design_offsets=arrays["design_offsets"] if "design_offsets" in arrays else np.zeros((0, 2)),
            across=arrays["across"] if "across" in arrays else np.zeros((0, 2)),  # D217: none, every contact both ways
            contour_clips=list(info["oas_paths"]) if uses_design_side(settings) else [])
    return result, info["saved"]
