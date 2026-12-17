"""Stitching by contours timed on synthetic two-dimensional mosaics of several patterns (2026-12-17).

The stitching stage only: placed_by_contours and overlap_distances on edge points made here, no images, so the
times say nothing about the extraction (denoising, upscaling) or about real images. Edge points: a point per pixel
along every outline, with noise across the edge; every image has its own stage error.

    python benchmarks/contour_search.py --out build/search_new.json
    python benchmarks/contour_search.py --out build/search_gpu.json --gpus 1
    python benchmarks/contour_search.py --compare build/search_old.json build/search_new.json

The same file times an earlier revision: run it with PYTHONPATH on that revision's src (the arguments that revision
does not have are left out), then --compare the two outputs: the times side by side and where the placements differ.
"""

import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np

import affine_ransac
from affine_ransac.contour_stitching import EdgePoints, overlap_distances, placed_by_contours
from affine_ransac.step_log import StepLog

try:  # the threads and GPUs of the stitching (D214); an earlier revision has neither
    from affine_ransac.contour_compute import computing
except ImportError:
    computing = None

PIXEL = 1.5     # nm
STEP = [PIXEL]  # nm between neighbouring edge points along an outline (--oversample: several per pixel)
FOV = [2880.0]  # nm: images of 1920 px (--pixels: another size)
OVERLAP = 0.1   # of the field, between neighbours
NOISE = 0.4     # nm across the edge, per point
SEED = 20261217


def outline(centre, half, turn, radius):
    """A rounded rectangle (half: its half lengths, nm; radius: of its corners) turned by `turn` rad, as (points,
    normals): a point per pixel along it, normals pointing out."""
    straight = [2 * (half[0] - radius), 2 * (half[1] - radius)]
    points, normals = [], []
    corner = np.array([half[0] - radius, half[1] - radius])
    for quarter in range(4):  # one corner arc and the straight side after it, anticlockwise
        angle = quarter * np.pi / 2
        sign = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]][quarter])
        arc = angle + np.arange(0, np.pi / 2, STEP[0] / radius)
        unit = np.column_stack([np.cos(arc), np.sin(arc)])
        points.append(sign * corner + radius * unit)
        normals.append(unit)
        length = straight[(quarter + 1) % 2]
        along = np.arange(0, length, STEP[0])
        direction = np.array([-np.sin(angle + np.pi / 2), np.cos(angle + np.pi / 2)])
        out = np.array([np.cos(angle + np.pi / 2), np.sin(angle + np.pi / 2)])
        start = sign * corner + radius * out
        points.append(start + along[:, None] * direction)
        normals.append(np.tile(out, (len(along), 1)))
    points, normals = np.concatenate(points), np.concatenate(normals)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    return centre + points @ rotation.T, normals @ rotation.T


def circle(centre, radius):
    angle = np.arange(0, 2 * np.pi, STEP[0] / radius)
    unit = np.column_stack([np.cos(angle), np.sin(angle)])
    return centre + radius * unit, unit


def pattern(name: str, extent, rng) -> list[tuple[np.ndarray, np.ndarray]]:
    """The outlines of one pattern over the mosaic's extent (x0, x1, y0, y1), as (points, normals) each."""
    x0, x1, y0, y1 = extent
    per_field = (x1 - x0) * (y1 - y0) / FOV[0] ** 2
    if name == "shapes":  # round shapes at random places: nothing repeats, about 150 an image
        return [circle(rng.uniform([x0, y0], [x1, y1]), rng.uniform(40, 90)) for _ in range(int(150 * per_field))]
    if name == "blobs":  # long line-like blobs, any direction, about 150 an image: many edge points
        return [outline(rng.uniform([x0, y0], [x1, y1]), [rng.uniform(150, 750), 30.0],
                        rng.choice([0.0, np.pi / 2, rng.uniform(0, np.pi)]), 25.0)
                for _ in range(int(150 * per_field))]
    if name == "holes":  # a staggered hole array, each hole a little off its place: it repeats within the window
        pitch, found = 120.0, []
        for row, y in enumerate(np.arange(y0, y1, pitch * np.sqrt(3) / 2)):
            for x in np.arange(x0 + (row % 2) * pitch / 2, x1, pitch):
                found.append(circle(np.array([x, y]) + rng.normal(0, 1.0, 2), 30.0))
        return found
    if name == "lines":  # vertical lines through every image, each edge with its own roughness
        y, found = np.arange(y0, y1, STEP[0]), []
        for centre in np.arange(x0, x1, 240.0):
            for side in (-1.0, 1.0):
                width = 40 * round(PIXEL / STEP[0]) + 1  # the roughness is smooth over 40 pixels
                wiggle = np.convolve(rng.normal(size=len(y) + width - 1), np.hanning(width), mode="valid")
                x = centre + side * 60.0 + 1.5 * wiggle / wiggle.std()
                found.append((np.column_stack([x, y]), np.tile([side, 0.0], (len(y), 1))))
        return found
    raise ValueError(name)


def mosaic(name: str, rows: int, columns: int, error_nm: float):
    """(edges, centers, fovs, errors): rows x columns images of this pattern, each really lying at its stage position
    plus its error (uniform within error_nm each way), reporting its edge points at the stage position."""
    rng = np.random.default_rng(SEED)
    step = (1 - OVERLAP) * FOV[0]
    centers = np.array([[c * step, -r * step] for r in range(rows) for c in range(columns)], dtype=float)
    reach = FOV[0] / 2 + error_nm + 10
    extent = (centers[:, 0].min() - reach, centers[:, 0].max() + reach,
              centers[:, 1].min() - reach, centers[:, 1].max() + reach)
    outlines = pattern(name, extent, rng)
    xy, normals = np.concatenate([o[0] for o in outlines]), np.concatenate([o[1] for o in outlines])
    order = np.argsort(xy[:, 0])  # so that each image looks at a slice only
    xy, normals = xy[order], normals[order]
    errors = rng.uniform(-error_nm, error_nm, centers.shape)
    edges = []
    for centre, error in zip(centers, errors):
        real = centre + error
        first, last = np.searchsorted(xy[:, 0], [real[0] - FOV[0] / 2 + PIXEL, real[0] + FOV[0] / 2 - PIXEL])
        part, facing = xy[first:last], normals[first:last]
        inside = np.abs(part[:, 1] - real[1]) < FOV[0] / 2 - PIXEL
        part, facing = part[inside], facing[inside]
        edges.append(EdgePoints(part - error + rng.normal(0, NOISE, (len(part), 1)) * facing, facing, STEP[0]))
    return edges, centers, np.full(centers.shape, FOV[0]), errors


def stitched(edges, centers, fovs, window: float) -> dict:
    """One placement and its overlap check, timed, with what it found."""
    log = StepLog()
    start = time.perf_counter()
    corrections, choices = placed_by_contours(edges, centers, fovs, window, PIXEL, log=log)
    placement = time.perf_counter() - start
    start = time.perf_counter()
    distances = overlap_distances(edges, centers, fovs, corrections, PIXEL)
    check = time.perf_counter() - start
    return dict(placement_s=placement, overlap_check_s=check, steps_s=log.seconds, work=log.counts,
                corrections=corrections.tolist(),
                choices=[[int(c.tile), int(c.pairs), float(c.rms_nm), int(c.positions), int(c.directions)]
                         for c in choices],
                overlap_rms=[float(d.rms_nm) for d in distances])


def run(arguments) -> dict:
    results = dict(source=str(Path(affine_ransac.__file__).parent), cases={})
    with contextlib.ExitStack() as stack:
        if computing is not None:
            compute = stack.enter_context(computing(arguments.threads, arguments.gpus))
            results["computes_on"] = compute.text()
            print(compute.text(), flush=True)
        timed_cases(arguments, results)
    return results


def timed_cases(arguments, results: dict):
    STEP[0], FOV[0] = PIXEL / arguments.oversample, arguments.pixels * PIXEL
    small = mosaic("shapes", 1, 2, 5.0)  # compiled loops and FFT plans made before anything is timed
    stitched(*small[:3], 25.0)
    for name in arguments.patterns:
        for window in arguments.windows:
            error = min(arguments.error, 0.3 * window)  # neighbours then lie within the window of each other
            edges, centers, fovs, errors = mosaic(name, arguments.rows, arguments.columns, error)
            key = (f"{name}, +-{window:g} nm" + (f", {arguments.oversample} points a pixel" if arguments.oversample > 1
                                                 else "") + (f", {arguments.pixels} px" if arguments.pixels != 1920
                                                             else ""))
            best = None
            for repeat in range(arguments.repeats):
                found = stitched(edges, centers, fovs, window)
                if best is None or found["placement_s"] < best["placement_s"]:
                    best = found
            placed = np.isfinite(np.array(best["corrections"])[:, 0])
            stayed = (set(range(len(edges))) - {c[0] for c in best["choices"]}).pop()
            off = np.array(best["corrections"])[placed] - (errors[placed] - errors[stayed])
            best.update(images=len(edges), edge_points=int(np.mean([len(e.xy) for e in edges])),
                        placed=int(placed.sum()), error_rms_nm=float(np.sqrt((off ** 2).sum(axis=1).mean())),
                        error_max_nm=float(np.abs(off).max()))
            results["cases"][key] = best
            slowest = max(best["steps_s"], key=best["steps_s"].get)
            print(f"{key}: {len(edges)} images of {best['edge_points']} edge points, placement "
                  f"{best['placement_s']:.2f} s, overlap check {best['overlap_check_s']:.2f} s; placed "
                  f"{best['placed']}, off the truth rms {best['error_rms_nm']:.3f} nm, largest "
                  f"{best['error_max_nm']:.2f} nm; slowest step: {slowest} ({best['steps_s'][slowest]:.2f} s)",
                  flush=True)


def compare(before: dict, after: dict):
    """The two runs side by side: the placement's time, and how far the corrections differ."""
    print(f"before: {before['source']} {before.get('computes_on', '')}\nafter:  {after['source']} "
          f"{after.get('computes_on', '')}")
    print(f"{'case':44} {'before s':>9} {'after s':>9} {'faster':>7}   corrections")
    for key, old in before["cases"].items():
        if key not in after["cases"]:
            continue
        new = after["cases"][key]
        a, b = np.array(old["corrections"]), np.array(new["corrections"])
        if np.array_equal(a, b, equal_nan=True):
            same = "identical"
        elif (np.isnan(a) != np.isnan(b)).any():
            same = f"{int((np.isnan(a[:, 0]) != np.isnan(b[:, 0])).sum())} image(s) placed by one only"
        else:
            apart = np.linalg.norm(a - b, axis=1)
            same = (f"{int((apart > 0).sum())} image(s) differ, by up to {np.nanmax(apart):.2e} nm "
                    f"({int((apart > PIXEL / 2).sum())} by more than half a pixel)")
        old_s, new_s = old["placement_s"] + old["overlap_check_s"], new["placement_s"] + new["overlap_check_s"]
        print(f"{key:44} {old_s:9.2f} {new_s:9.2f} {old_s / new_s:6.1f}x   {same}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patterns", nargs="+", default=["shapes", "blobs", "holes", "lines"])
    parser.add_argument("--windows", nargs="+", type=float, default=[160.0, 25.0])
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--columns", type=int, default=5)
    parser.add_argument("--error", type=float, default=20.0, help="stage error, nm each way")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--oversample", type=int, default=1, help="edge points per pixel along an outline")
    parser.add_argument("--pixels", type=int, default=1920, help="the images' side in pixels")
    parser.add_argument("--gpus", type=int, default=0, help="GPUs for the searches (-1: all); the CPU without")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads; every logical CPU without")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", nargs=2, type=Path)
    arguments = parser.parse_args()
    if arguments.compare:
        compare(*[json.loads(path.read_text()) for path in arguments.compare])
        return
    results = run(arguments)
    if arguments.out:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
