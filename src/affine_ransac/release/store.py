"""The store of every image's extraction (docs/SPEC.md "The store", D193): one file per image in a folder beside the
run file, so that a restart extracts only the images whose extraction would change.

- What is stored: pattern contacts, process_tile's TileResult without its pixels (both detections with their
  outlines, the design contacts and their flags, the counters and times, the image's shape); pattern contours, what
  the stitching by contours takes (release.analysis._timed_edge_tile: the edge points, the counts, the pixel size and
  the step times). Horizontal L/S is not stored: its worker is sent the whole Settings.
- The key (extraction_key): built from what the extraction is sent (the plain values and options of its worker), the
  name, size and modification time of the files it reads, the kind and EXTRACTION, so a contour setting that changes
  re-extracts and a stitching or calibration setting does not, without a list of settings to keep up to date. A stored
  file with another key is extracted again and replaced.
- Files: plain arrays (np.savez_compressed) and JSON text for the scalars, read with allow_pickle=False; written under
  a temporary name and renamed, so a killed run never leaves half a file. A file that cannot be read, or is of
  another layout, counts as not stored. The outlines of a stored image are read from its file when they are asked for
  (StoredOutlines), never kept, so a run of thousands of stored images does not hold them all.
"""

import contextlib
import hashlib
import json
import os
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from affine_ransac.contour_stitching import EdgePoints
from affine_ransac.features.contact import DetectedContacts
from affine_ransac.pipeline import DesignContacts, TileResult

# Raised by one whenever the same image and options would give another extraction (docs/SPEC.md, "Versions and run
# files"; tests/test_release_versions.py holds what each number extracts): every stored image is then extracted again.
EXTRACTION = 1
STORE_NAME = "MaskReg_store"
DETECTIONS = ("otsu", "refined")  # the two detections of a TileResult, each with its outlines
# A stored file that raises one of these on reading counts as not stored
READ_ERRORS = (OSError, EOFError, ValueError, KeyError, IndexError, TypeError, AttributeError, zipfile.BadZipFile)


class StoreError(ValueError):
    """The outlines of a stored image changed or cannot be read since the run that read it."""


def folder_key(folder) -> str:
    """A data folder's name in the user's cache folder: its full path, hashed (cache.cache_paths too)."""
    return hashlib.sha1(str(Path(folder).resolve()).lower().encode()).hexdigest()[:16]


def store_paths(folder, user_cache_dir) -> list[Path]:
    """Where the store of `folder` may be, in that order: beside its run file (cache.cache_paths), in the data folder,
    else under the user's cache folder (None: not there)."""
    paths = [Path(folder) / STORE_NAME]
    return paths + ([Path(user_cache_dir) / f"{folder_key(folder)}_{STORE_NAME}"] if user_cache_dir else [])


def plain(value, floats: bool = False):
    """value as JSON values: numpy scalars as Python ones, tuples and arrays as lists, paths as text. floats: every
    number as a float, so that a value sent as 5 or as 5.0 gives the same key."""
    if isinstance(value, dict):
        return {str(name): plain(item, floats) for name, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(item, floats) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Path):
        return str(value)
    if floats and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return value


def file_identity(path) -> list | None:
    """[name, size, modification time in ns] of a file; None for no file or one that cannot be found."""
    if path is None:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return [Path(path).name, stat.st_size, stat.st_mtime_ns]


def extraction_key(kind: str, files: list, values) -> str:
    """The key of one image's extraction: a hash of the kind ("contacts", "contours"), EXTRACTION, the identity of the
    files it reads (file_identity: name, size, time; where they are does not count) and the plain values it is sent
    besides them (centre, field, layer, every option)."""
    text = json.dumps({"kind": kind, "extraction": EXTRACTION, "files": [file_identity(f) for f in files],
                       "values": plain(values, floats=True)}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class Entry:
    """One image's file in the store and the key its stored extraction must have (Store.entry). Sent to the worker
    processes, which store what they extract."""
    path: Path
    key: str
    kind: str                    # "contacts" or "contours"
    use_stored: bool = True      # False (Restart from the images): what is stored is not read, only replaced

    def write(self, arrays: dict, info: dict) -> str:
        """Store an extraction: its arrays and its scalars (info, as JSON), under a temporary name, then renamed. Returns
        why it could not be written ("" if it was)."""
        part = self.path.with_name(f"{self.path.name}.{os.getpid()}.part")
        text = json.dumps(plain({**info, "key": self.key, "kind": self.kind, "extraction": EXTRACTION}))
        try:
            with open(part, "wb") as f:  # a file object: np.savez would add .npz to a name without it
                np.savez_compressed(f, info=np.array(text), **arrays)
            os.replace(part, self.path)
            return ""
        except OSError as error:
            with contextlib.suppress(OSError):
                part.unlink(missing_ok=True)
            return f"{type(error).__name__}: {error}"

    def read(self, convert) -> tuple[object, str]:
        """(convert(info, arrays), "") of the stored extraction if it has this key; (None, "") if there is none, it has
        another key or use_stored is off; (None, why) if the file cannot be read or is of another layout."""
        if not self.use_stored or not self.path.is_file():
            return None, ""
        try:
            with np.load(self.path, allow_pickle=False) as arrays:
                info = json.loads(str(arrays["info"]))
                return (convert(info, arrays) if info["key"] == self.key else None), ""
        except READ_ERRORS as error:
            return None, f"{self.path.name} ({type(error).__name__}: {error})"

    def write_tile(self, tile: TileResult) -> str:
        """Store an image's contacts (process_tile): everything but its pixels. Returns why it could not be written
        ("" if it was)."""
        arrays = {"design/centers": tile.design.centers, "design/shift_nm": tile.design.shift_nm}
        info = {"shape": tile.shape, "pixel_size_nm": tile.pixel_size_nm, "seconds": tile.seconds,
                "low_contrast": tile.low_contrast,
                "design": {"reversed": tile.design.reversed, "match_fraction": tile.design.match_fraction,
                           "ok": tile.design.ok, "ambiguous": tile.design.ambiguous}}
        for name in DETECTIONS:
            found = getattr(tile, name)
            arrays[f"{name}/centers"], arrays[f"{name}/areas"] = found.centers, found.areas
            arrays[f"{name}/points"] = np.concatenate(found.contours) if len(found.contours) else np.zeros((0, 2))
            arrays[f"{name}/start"] = np.cumsum([0] + [len(c) for c in found.contours]).astype(np.int64)
            info[name] = {"threshold": found.threshold, "left_out": found.left_out}
        return self.write(arrays, info)

    def tile(self, arguments: tuple) -> tuple[TileResult | None, str]:
        """The stored contacts of this image as a TileResult without its pixels, its outlines read from the file when
        asked for (StoredOutlines); and why the file could not be read, as Entry.read. arguments: what process_tile is
        sent (image, .oas, centre, field, layer): the .oas path, centre and field are taken from them."""
        _, oas_path, center, fov, _ = arguments

        def tile(info, arrays):
            def detection(name):
                if f"{name}/points" not in arrays.files or f"{name}/start" not in arrays.files:
                    raise KeyError(f"{name}/points")  # another layout
                centers = arrays[f"{name}/centers"]
                return DetectedContacts(centers, arrays[f"{name}/areas"], StoredOutlines(self, name, len(centers)),
                                        info[name]["threshold"], info[name]["left_out"])
            d = info["design"]
            design = DesignContacts(arrays["design/centers"], d["reversed"], d["match_fraction"], d["ok"],
                                    arrays["design/shift_nm"], d["ambiguous"])
            return TileResult(None, np.asarray(center, dtype=float), np.asarray(fov, dtype=float),
                              info["pixel_size_nm"], detection("otsu"), detection("refined"), design,
                              None if oas_path is None else Path(oas_path), info["seconds"], info["low_contrast"],
                              stored_shape=tuple(info["shape"]))
        return self.read(tile)

    def write_edges(self, found: tuple) -> str:
        """Store an image's contours as the stitching by contours takes them: found = ((EdgePoints, closed, open, pixel
        nm), step seconds, step counts), release.analysis._timed_edge_tile's result. Returns why it could not be
        written ("" if it was)."""
        (points, closed, opened, pixel_nm), seconds, counts = found
        return self.write({"xy": points.xy, "normals": points.normals},
                          {"step_nm": points.step_nm, "closed": closed, "open": opened, "pixel_nm": pixel_nm,
                           "seconds": seconds, "counts": counts})

    def edges(self) -> tuple[tuple | None, str]:
        """The stored contours of this image as write_edges took them; and why the file could not be read, as
        Entry.read."""
        def edges(info, arrays):
            points = EdgePoints(arrays["xy"], arrays["normals"], info["step_nm"])
            return (points, info["closed"], info["open"], info["pixel_nm"]), info["seconds"], info["counts"]
        return self.read(edges)


class StoredOutlines(Sequence):
    """The outlines (pixel frame) of one detection of a stored image, as TileResult.otsu.contours: read from its file
    each time they are asked for and never kept, so that a run of thousands of stored images holds none of them in
    memory. StoreError if the file changed (another key) or cannot be read."""

    def __init__(self, entry: Entry, name: str, count: int):
        self.entry, self.name, self.count = entry, name, count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index):
        return self.read()[index]

    def __iter__(self):
        return iter(self.read())

    def read(self) -> list[np.ndarray]:
        def outlines(info, arrays):
            points, start = arrays[f"{self.name}/points"], arrays[f"{self.name}/start"]
            return np.split(points, start[1:-1]) if len(start) > 1 else []
        found, problem = self.entry.read(outlines)
        if found is None:
            raise StoreError(f"The stored outlines of {self.entry.path.name} changed or cannot be read since the run "
                             f"({problem or 'stored again with other settings'}): restart the analysis")
        return found


@dataclass
class Store:
    """Where a run keeps each image's extraction (store_for), and whether it may use what is there."""
    folder: Path
    read: bool = True  # False (Restart from the images): every image is extracted again and its file replaced

    def entry(self, kind: str, files: list, values) -> Entry:
        """The file of the image files[0] (named after it) and the key its extraction must have: extraction_key of
        the files it reads and the plain values it is sent besides them."""
        return Entry(self.folder / f"{Path(files[0]).name}.npz", extraction_key(kind, files, values), kind, self.read)

    def summary(self) -> str:
        """Where the store is and how large, for the log."""
        sizes = [path.stat().st_size for path in self.folder.glob("*.npz")]
        return f"Store: {self.folder}, {len(sizes)} image(s), {sum(sizes) / 2 ** 20:,.1f} MiB"


def store_for(folder, user_cache_dir, log, read: bool = True) -> Store | None:
    """The store of an image folder's runs: the first of store_paths that can be written (made if missing). None if
    none can, logged with !!: the run then goes on without it. read: False for Restart from the images."""
    problems = []
    for path in store_paths(folder, user_cache_dir):
        probe = path / f"probe.{os.getpid()}.part"
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe.write_bytes(b"")
            probe.unlink()
            return Store(path, read)
        except OSError as error:
            problems.append(f"{path}: {error}")
    log(f"!! The store cannot be written ({'; '.join(problems)}): every image is extracted and nothing is stored")
    return None
