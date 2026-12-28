"""
Keep the WebUI progress monotonic.

The amount of detected regions is only known after the image was generated, so the
original approach (`job_count += regions`) made the bar hit 100% and then jump back.
Instead, reserve one slot per image per tab in advance, and split the slot once the
amount of regions is known.
"""

from contextlib import contextmanager

from modules.shared import state

_reserved_for: float = None


def reserve(jobs_per_batch: int, slots_per_batch: int):
    """`jobs_per_batch`: jobs the WebUI already counted for each batch (2 with Hires. fix)"""
    global _reserved_for

    # Grid scripts call `process_images` repeatedly with the total already known
    if _reserved_for == state.time_start or state.job_count <= 0:
        return

    batches = max(1, state.job_count // jobs_per_batch)
    state.job_count += batches * slots_per_batch
    _reserved_for = state.time_start


class Slot:
    def __init__(self, label: str):
        self.label = label
        self.job_no: int = state.job_no
        self.job_count: int = state.job_count

    def split(self, n: int):
        """scaling both sides keeps the current progress the same"""
        state.job_no = self.job_no * n
        state.job_count = self.job_count * n

    def region(self, i: int, n: int):
        state.job_no = self.job_no * n + i
        state.sampling_step = 0
        state.textinfo = f"{self.label}: Inpainting {i + 1}/{n}"


@contextmanager
def progress_slot(label: str):
    if _reserved_for != state.time_start:
        state.job_count = max(state.job_count, state.job_no) + 1

    current = Slot(label)
    textinfo = state.textinfo
    state.sampling_step = 0
    state.textinfo = f"{label}: Detecting"

    try:
        yield current
    finally:
        state.job_no = current.job_no + 1
        state.job_count = current.job_count
        state.sampling_step = 0
        state.textinfo = textinfo
