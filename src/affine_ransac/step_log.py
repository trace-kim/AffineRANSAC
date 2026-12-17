"""Where the time of a search goes: seconds per step and counts (docs/SPEC.md D157; the contour diagnosis log)."""

import threading
import time
from contextlib import contextmanager


class StepLog:
    """The seconds each named step took, in the order the steps first ran, and counts of what they worked on. Steps
    run by several threads at the same time add up each thread's seconds: more than the time that passed."""

    def __init__(self):
        self.seconds: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.failed_step: str | None = None
        self._lock = threading.Lock()

    def add(self, step: str, seconds: float):
        """Add to a step's time (a step run several times adds up)."""
        with self._lock:
            self.seconds[step] = self.seconds.get(step, 0.0) + seconds

    def count(self, name: str, more: int = 1):
        """Add to a count (safe from several threads at once)."""
        with self._lock:
            self.counts[name] = self.counts.get(name, 0) + more


@contextmanager
def timed(log: StepLog | None, step: str):
    """Time the block as this step of the log; no log: nothing."""
    start = time.perf_counter()
    try:
        yield
    except Exception:
        if log is not None and log.failed_step is None:
            log.failed_step = step
        raise
    finally:
        if log is not None:
            log.add(step, time.perf_counter() - start)
