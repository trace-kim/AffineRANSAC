"""The threads and GPUs of the stitching by contours (contour_compute, D214): the same numbers on any of them.

The tests on a GPU run where CuPy finds one that works (the `gpu` extra and an NVIDIA driver); elsewhere they are
skipped, and the GPU's steps are checked on NumPy arrays in test_contour_grid."""

import threading

import numpy as np
import pytest

from affine_ransac import contour_compute, contour_grid
from affine_ransac.contour_compute import ALL_GPUS, Compute, computing, current
from affine_ransac.contour_stitching import overlap_distances, placed_by_contours
from affine_ransac.step_log import StepLog
from test_contour_grid import few_runs, search_grids
from test_contour_stitching import PIXEL, WINDOW, holes, wide_mosaic

HAS_GPU = bool(contour_compute.working_gpus(1)[0])
needs_gpu = pytest.mark.skipif(not HAS_GPU, reason="no CUDA GPU that CuPy can use on this PC")


def mosaic():
    """Nine images of jittered holes with stage errors inside the window: an inner image has 8 neighbours."""
    rng = np.random.default_rng(214)
    errors = rng.uniform(-50, 50, (9, 2))
    return wide_mosaic(holes(rng, 80.0, 15.0), errors, rng, 3)


def stitched(edges, centers, fovs, **how):
    """The placement, how each image was placed, the overlap check and the work counted, computed this way."""
    log = StepLog()
    with computing(**how):
        corrections, choices = placed_by_contours(edges, centers, fovs, WINDOW, PIXEL, log=log)
        distances = overlap_distances(edges, centers, fovs, corrections, PIXEL)
    placed = [(c.tile, c.correction.tolist(), c.pairs, c.rms_nm, c.positions, c.directions) for c in choices]
    return corrections, placed, [(d.i, d.j, d.pairs, d.rms_nm) for d in distances], log.counts


def assert_same(one, other):
    assert np.array_equal(one[0], other[0], equal_nan=True)  # bit for bit
    assert one[1] == other[1] and one[2] == other[2]


def test_one_thread_and_many_place_every_image_the_same():
    images = mosaic()
    alone, many = stitched(*images, threads=1), stitched(*images, threads=6)
    assert not np.isnan(alone[0]).any()
    assert_same(alone, many)
    assert alone[3] == many[3]  # the same searches, shifts and refinements, counted from several threads


def test_a_run_without_a_usable_gpu_computes_on_the_cpu_and_says_so(monkeypatch):
    monkeypatch.setattr(contour_compute, "gpu_names", lambda: ([], "CuPy is not installed"))
    images, said = mosaic(), []
    with computing(threads=2, gpus=2, log=said.append) as compute:
        assert compute.devices == [] and compute.text().startswith("!! ")
        assert "CuPy is not installed" in compute.text() and "the same placement" in compute.text()
        found = placed_by_contours(*images, WINDOW, PIXEL)[0]
    assert np.array_equal(found, stitched(*images, threads=2)[0]) and said == []


def test_the_usual_compute_has_no_gpu_and_a_block_puts_it_back():
    usual = current()
    assert usual.devices == [] and "GPU" not in usual.text() and current() is usual
    with computing(threads=3) as inside:
        assert current() is inside and inside.threads == 3 and "3 CPU threads" in inside.text()
        with computing(threads=1) as inner:
            assert current() is inner and "1 CPU thread" in inner.text()
        assert current() is inside
    assert current() is usual


def test_map_keeps_the_order_and_runs_a_map_inside_a_map_without_waiting_for_itself():
    with computing(threads=4) as compute:
        together = threading.Barrier(2, timeout=30)  # passed only by two jobs running at the same time

        def squares(n):
            if n in (3, 1):
                together.wait()
            assert threading.current_thread().name.startswith("contour-image")
            return compute.map(lambda k: k * k, range(n))  # inside a pool thread: one after the other, there

        assert compute.map(squares, [3, 1, 4, 2]) == [[0, 1, 4], [0], [0, 1, 4, 9], [0, 1]]
        assert compute.map(lambda n: threading.current_thread().name, [2]) == [threading.current_thread().name]
        assert compute.map(squares, []) == []
    with computing(threads=1) as compute:
        assert compute.map(lambda k: threading.current_thread().name, [1, 2]) == [threading.current_thread().name] * 2


def test_tree_queries_take_a_thread_per_few_thousand_points():
    compute = Compute(threads=8)
    try:
        few = contour_compute.FEW_POINTS
        assert [compute.workers(n) for n in (0, few - 1, few, 3 * few, 100 * few)] == [1, 1, 1, 3, 8]
    finally:
        compute.close()


def test_a_failing_gpu_search_is_done_on_the_cpu_and_logged_once(monkeypatch):
    # A Compute whose GPU thread fails at every search (as out of memory would): the CPU's numbers, one log line.
    few_runs(monkeypatch)
    said, compute = [], Compute(threads=2, log=None)
    try:
        compute.log = said.append
        compute._gpus = compute._sectors  # any pool: the search fails before it uses a device

        def out_of_memory(*arguments):
            raise MemoryError("out of memory")

        compute._on_gpu = out_of_memory
        for grid in search_grids():
            expected = contour_grid.window_sums(grid, 19, 3.0, False)
            assert expected[2].get("fft_sectors", 0) > 0  # some sectors are the GPU's
            found = compute.window_sums(grid, 19, 3.0, False)
            np.testing.assert_array_equal(found[0], expected[0])
            assert found[2] == expected[2]
        assert len(said) == 1 and said[0].startswith("!! ") and "MemoryError" in said[0] and compute.failed == 2
    finally:
        compute._gpus = None
        compute.close()


@needs_gpu
@pytest.mark.parametrize("gate_px", [3.0, 2.5])
def test_a_gpu_gives_the_sums_of_the_cpu(gate_px, monkeypatch):
    import cupy

    from affine_ransac import contour_gpu
    few_runs(monkeypatch)
    want_near = gate_px == 2.5
    for grid in search_grids():
        expected = contour_grid.window_sums(grid, 19, gate_px, want_near)
        found = contour_gpu.window_sums(cupy, grid, 19, gate_px, want_near)  # every sector on the GPU
        np.testing.assert_array_equal(found[0], expected[0])
        if want_near:
            np.testing.assert_array_equal(found[1], expected[1])
        with computing(threads=2, gpus=1) as compute:  # the sectors that need the FFT on the GPU, the rest on the CPU
            mixed = compute.window_sums(grid, 19, gate_px, want_near)
            assert compute.failed == 0 and mixed[2]["gpu_sectors"] == expected[2]["fft_sectors"]
        np.testing.assert_array_equal(mixed[0], expected[0])
        if want_near:
            np.testing.assert_array_equal(mixed[1], expected[1])


@needs_gpu
def test_a_gpu_and_every_gpu_place_every_image_as_the_cpu_does():
    images, said = mosaic(), []
    cpu = stitched(*images, threads=4)
    for gpus in (1, ALL_GPUS, 99):  # more than there are: those found
        with computing(gpus=gpus, log=said.append) as compute:
            assert len(compute.devices) >= 1 and "GPU" in compute.text() and not compute.text().startswith("!!")
            assert (gpus == 99) == ("99 asked for" in compute.text())
        on_gpu = stitched(*images, threads=4, gpus=gpus, log=said.append)
        assert_same(cpu, on_gpu)
        assert on_gpu[3].get("gpu_sectors", 0) > 0 and on_gpu[3]["grid_cells"] == cpu[3]["grid_cells"]
    assert said == []  # no search failed


@needs_gpu
def test_two_gpu_threads_take_searches_at_the_same_time_each_with_a_device_from_the_list(monkeypatch):
    # The one GPU of a PC stands for two here: two worker threads, each with its own entry of the device list.
    few_runs(monkeypatch)
    monkeypatch.setattr(contour_compute, "working_gpus", lambda wanted: ([0, 0], ""))
    grids = search_grids()
    with computing(threads=4, gpus=2) as compute:
        assert "on 2 GPUs (" in compute.text()
        together, on_gpu, used = threading.Barrier(2, timeout=60), compute._on_gpu, set()

        def both_at_once(*arguments):
            together.wait()  # passed only while the other GPU thread has a search too
            used.add(threading.current_thread().name)
            return on_gpu(*arguments)

        compute._on_gpu = both_at_once
        found = compute.map(lambda grid: compute.window_sums(grid, 19, 3.0, False), grids)
        assert compute.failed == 0 and len(used) == 2
    for grid, sums in zip(grids, found):
        np.testing.assert_array_equal(sums[0], contour_grid.window_sums(grid, 19, 3.0, False)[0])
