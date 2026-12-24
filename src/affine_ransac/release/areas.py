"""Areas (docs/SPEC.md D190, D228): named rectangles in mask coordinates, drawn by the user over a run's layout. An area
ticked in the Registration tab has the run's kind of affine fitted on its contacts alone, and the tab shows their maps,
profiles and summary (release.analysis.calibrated_areas); the run itself stays as it is. A contact belongs to every
area whose rectangle holds its design position, so one in two rectangles (a corner of a frame) belongs to both.

Saved with the run (its info, cache.run_arrays) and to an areas file (JSON, nm) for the next dataset of the same
layout: the areas are in mask coordinates, so they fit every dataset measured on the same design."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Area:
    name: str
    x_nm: tuple[float, float]  # (low, high), mask nm
    y_nm: tuple[float, float]

    def contains(self, points_nm: np.ndarray) -> np.ndarray:
        """(N,) bool: the points (N, 2), mask nm, inside the rectangle (edges included)."""
        x, y = points_nm[:, 0], points_nm[:, 1]
        return (x >= self.x_nm[0]) & (x <= self.x_nm[1]) & (y >= self.y_nm[0]) & (y <= self.y_nm[1])


def area_between(name: str, corner_a_nm, corner_b_nm) -> Area:
    """The area with these two opposite corners (x, y), mask nm, in any order."""
    (xa, ya), (xb, yb) = corner_a_nm, corner_b_nm
    return Area(name, (float(min(xa, xb)), float(max(xa, xb))), (float(min(ya, yb)), float(max(ya, yb))))


def in_areas(points_nm: np.ndarray, areas: list[Area]) -> np.ndarray:
    """(N, n_areas) bool: whether each point (N, 2), mask nm, lies in each area."""
    return np.column_stack([a.contains(points_nm) for a in areas]) if areas else np.zeros((len(points_nm), 0), bool)


def areas_to_list(areas: list[Area]) -> list[dict]:
    """The areas as plain values (the run file's info, the areas file)."""
    return [{"name": a.name, "x_nm": list(a.x_nm), "y_nm": list(a.y_nm)} for a in areas]


def areas_from_list(values: list[dict]) -> list[Area]:
    """The areas from areas_to_list. Raises ValueError for anything else."""
    try:
        return [area_between(str(v["name"]), (v["x_nm"][0], v["y_nm"][0]), (v["x_nm"][1], v["y_nm"][1]))
                for v in values]
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise ValueError(f"not a list of areas ({type(error).__name__}: {error})") from error


def write_areas(path, areas: list[Area]):
    Path(path).write_text(json.dumps({"areas": areas_to_list(areas)}, indent=1), encoding="utf-8")


def read_areas(path) -> list[Area]:
    """The areas of an areas file (write_areas). Raises ValueError if it is not one."""
    try:
        values = json.loads(Path(path).read_text(encoding="utf-8"))["areas"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"{Path(path).name} is not an areas file ({type(error).__name__}: {error})") from error
    return areas_from_list(values)
