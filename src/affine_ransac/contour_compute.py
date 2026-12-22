"""How the stitching by contours computes (docs/SPEC.md S5, D214): on how many CPU threads, and its searches of every
shift on which GPUs.

The numbers do not depend on it. The searches sum whole numbers (contour_grid), exact on the CPU and on a GPU; the
rest (the trees' queries, the images searched at the same time) gives each result from the same inputs whatever runs
beside it. So a run on one thread, on every thread, on one GPU or on several places every image the same. The design
comparison takes another way where a GPU is chosen (all images at once, contour_design.design_offsets, D223), so its
numbers differ a little between a run with a GPU and one without; not with the number of threads or of GPUs.

- Compute: the threads and GPUs of one run. current(): the one in use.
- computing(): use another one for a block (a run's choice of GPUs), closed afterwards.
- gpu_names(): the GPUs CuPy finds on this PC, for the choice.

A GPU needs CuPy (the `gpu` extra of pyproject.toml) and an NVIDIA driver; without them, or after an error on the
GPU, the CPU does the search.
"""

import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np

from affine_ransac import contour_gpu, contour_grid

AT_ONCE = 8        # the images searched at the same time, and the facing sectors of one search on the CPU
FEW_POINTS = 4096  # a tree query takes a thread for every so many points: fewer are not worth starting one
ALL_GPUS = -1      # gpus: every GPU found
CELLS_AT_ONCE = 1 << 23  # grid cells of the overlaps a GPU searches in one go (all images at once, D220)
BYTES_PER_CELL = 64      # the GPU memory counted for each (measured: 29; 78 where a stack is done again in float64)


def gpu_names() -> tuple[list[str], str]:
    """(the names of the CUDA GPUs CuPy can use here, in their order; why there is none, in words)."""
    try:
        import cupy
        count = cupy.cuda.runtime.getDeviceCount()
        names = []
        for device in range(count):
            name = cupy.cuda.runtime.getDeviceProperties(device)["name"]
            names.append(name.decode() if isinstance(name, bytes) else str(name))
        return names, "" if names else "no CUDA GPU found"
    except ImportError:
        return [], "CuPy is not installed (pip install -e \".[gpu]\")"
    except Exception as error:  # no driver, no CUDA libraries
        return [], f"{type(error).__name__}: {error}"


def working_gpus(wanted: int) -> tuple[list[int], str]:
    """(the devices to use: the first `wanted` found, all with ALL_GPUS, each tried with one small search; why fewer
    than asked for, in words)."""
    names, problem = gpu_names()
    devices = list(range(len(names) if wanted == ALL_GPUS else min(wanted, len(names))))
    if not devices:
        return [], problem
    try:
        import cupy
        for device in devices:
            with cupy.cuda.Device(device):
                cupy.fft.irfft2(cupy.fft.rfft2(cupy.ones((4, 4))), s=(4, 4)).get()
    except Exception as error:  # e.g. the FFT library is missing
        return [], f"{type(error).__name__}: {error}"
    return devices, "" if wanted in (ALL_GPUS, len(devices)) else f"{wanted} asked for, {len(names)} found"


class Compute:
    """The CPU threads and GPUs of the stitching by contours.

    threads: None, every logical CPU. gpus: how many GPUs do the searches of every shift (0: the CPU; ALL_GPUS: every
    one found; more than found: those found). log(text): told once if a search on a GPU fails (it is then done on the
    CPU: the same numbers)."""

    def __init__(self, threads: int | None = None, gpus: int = 0, log=None):
        self.threads = max(1, threads or os.cpu_count() or 1)
        self.log = log or (lambda text: None)
        self.devices, self.problem = working_gpus(gpus) if gpus else ([], "")
        self.asked, self.failed, self._failing = gpus, 0, threading.Lock()
        self.names = [gpu_names()[0][d] for d in self.devices]
        self._inside = threading.local()
        at_once = min(self.threads, AT_ONCE)
        self._images = ThreadPoolExecutor(at_once, "contour-image") if at_once > 1 else None
        self._sectors = ThreadPoolExecutor(at_once, "contour-sector") if at_once > 1 else None
        self._gpus = None
        if self.devices:  # one thread per GPU, each with its own device for good
            waiting = queue.SimpleQueue()
            for device in self.devices:
                waiting.put(device)
            self._gpus = ThreadPoolExecutor(len(self.devices), "contour-gpu", initializer=self._take_gpu,
                                            initargs=(waiting,))

    def _take_gpu(self, waiting):
        """A GPU thread starts: the next device is its own; the FFT plans it keeps for the grid sizes that come
        again may take an eighth of the device's memory."""
        import cupy
        self._inside.device = waiting.get()
        with cupy.cuda.Device(self._inside.device) as device:
            cupy.fft.config.get_plan_cache().set_memsize(device.mem_info[1] // 8)

    def window_sums(self, grid, size: int, gate_px: float, want_near: bool):
        """contour_grid.window_sums on the CPU threads; the facing sectors that need the FFT on a GPU if this run
        has one (the next free one)."""
        if self._gpus is not None:
            def on_gpu(sectors):
                return self._gpus.submit(self._on_gpu, grid, size, gate_px, want_near, sectors).result()
            try:
                return contour_grid.window_sums(grid, size, gate_px, want_near, self._sectors, on_gpu)
            except Exception as error:  # e.g. out of GPU memory: the CPU gives the same numbers
                self._tell_failed(error)
        return contour_grid.window_sums(grid, size, gate_px, want_near, self._sectors)

    def _tell_failed(self, error: Exception):
        """Count a search that failed on a GPU; the first one is told."""
        with self._failing:
            self.failed += 1
            first = self.failed == 1
        if first:
            self.log(f"!! A search on the GPU failed ({type(error).__name__}: {error}): done on the CPU, "
                     f"which gives the same numbers; the later ones are tried on the GPU again")

    def _on_gpu(self, grid, size, gate_px, want_near, sectors):
        import cupy
        with cupy.cuda.Device(self._inside.device):
            try:
                return contour_gpu.window_sums(cupy, grid, size, gate_px, want_near, sectors)
            except Exception:  # leave the device's memory free for the next search
                self._free_gpu()
                raise

    def _free_gpu(self):
        """Give back the memory this thread's device holds for later use (its FFT plans, CuPy's free blocks)."""
        import cupy
        with cupy.cuda.Device(self._inside.device):
            cupy.fft.config.get_plan_cache().clear()
            cupy.get_default_memory_pool().free_all_blocks()

    def map(self, function, items) -> list:
        """function(item) for every item, in the items' order: several at the same time where that helps (each must
        depend on nothing the others change)."""
        items = list(items)
        if self._images is None or len(items) < 2 or getattr(self._inside, "busy", False):
            return [function(item) for item in items]

        def work(item):
            self._inside.busy = True  # a map inside a map runs in its own thread: the pool cannot wait for itself
            return function(item)

        return list(self._images.map(work, items))

    def batches(self, work, batches):
        """work(batch, xp) of every batch, given one after the other in their order, each as soon as it and those before
        it are done (all images at once, D220): on the GPUs, every one taking the next batch that waits (xp: CuPy, the
        thread's own device being the current one), or without a GPU on the CPU threads, several at the same time (xp:
        NumPy). A batch that fails on a GPU is done on the CPU: the same numbers. Closed early (a cancelled run), the
        batches not begun are dropped."""
        pool = self._images if self._gpus is None else self._gpus
        if pool is None:
            yield from (work(batch, np) for batch in batches)
            return

        def on_cpu(batch):
            self._inside.busy = True  # as in map
            return work(batch, np)

        def on_gpu(batch):
            import cupy
            with cupy.cuda.Device(self._inside.device):
                try:
                    return work(batch, cupy)
                except Exception as error:  # e.g. out of GPU memory
                    self._free_gpu()
                    self._tell_failed(error)
            return work(batch, np)

        waiting = [pool.submit(on_cpu if self._gpus is None else on_gpu, batch) for batch in batches]
        try:
            for done in waiting:
                yield done.result()
        finally:
            for other in waiting:
                other.cancel()

    def cells_at_once(self) -> int:
        """How many grid cells a batch of overlaps may hold (contour_gpu.closeness_sums): what half the free memory of
        the fullest GPU takes at BYTES_PER_CELL each, CELLS_AT_ONCE at most; 0 without a GPU (one overlap at a
        time)."""
        if not self.devices:
            return 0
        import cupy
        free = min(cupy.cuda.Device(device).mem_info[0] for device in self.devices)
        return min(CELLS_AT_ONCE, free // 2 // BYTES_PER_CELL)

    def workers(self, points: int) -> int:
        """The threads for a tree query of this many points (scipy's cKDTree.query workers): one per FEW_POINTS."""
        return max(1, min(self.threads, points // FEW_POINTS))

    def text(self) -> str:
        """What this run computes on, for the log."""
        text = f"Stitching by contours computes on {self.threads} CPU thread{'s' if self.threads > 1 else ''}"
        if self.devices:
            names = ", ".join(f"{d}: {name}" for d, name in zip(self.devices, self.names))
            text += f"; its searches of every shift on {len(self.devices)} GPU{'s' if len(self.devices) > 1 else ''} ({names})"
            return text + (f" ({self.problem})" if self.problem else "")
        if self.asked:
            return (f"!! {text}: no GPU could be used ({self.problem}), so the CPU does the searches (the same "
                    f"placement)")
        return text

    def close(self):
        """End the threads and give the GPUs' memory back."""
        if self._gpus is not None:  # every GPU thread frees its own device: each waits for the others to take one
            together = threading.Barrier(len(self.devices), timeout=60)

            def free(device):
                try:
                    together.wait()
                finally:
                    self._free_gpu()

            try:
                list(self._gpus.map(free, self.devices))
            except Exception:  # a GPU that stopped working: nothing to give back
                pass
        for pool in (self._images, self._sectors, self._gpus):
            if pool is not None:
                pool.shutdown(wait=True)


_current: Compute | None = None
_usual: Compute | None = None


def current() -> Compute:
    """The Compute in use: that of computing() if inside one, else one on every CPU thread and no GPU, made at the
    first need and kept."""
    global _usual
    if _current is not None:
        return _current
    if _usual is None:
        _usual = Compute()
    return _usual


@contextmanager
def computing(threads: int | None = None, gpus: int = 0, log=None):
    """Within the block the stitching by contours computes on these threads and GPUs (Compute's arguments); the
    Compute is given, and closed at the end."""
    global _current
    before, _current = _current, Compute(threads, gpus, log)
    try:
        yield _current
    finally:
        _current.close()
        _current = before
