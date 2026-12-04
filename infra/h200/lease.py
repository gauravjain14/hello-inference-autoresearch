"""Multi-GPU leasing for lane A jobs on top of arc.gpu_lease (the shared 5-GPU cap).

A job waits, holding nothing, until all of its GPUs fit under the cap, then takes them as 1-GPU leases in quick
succession. Holding nothing while waiting keeps other lanes' 1-GPU jobs running; taking them together keeps a 4-GPU
job from being starved by 1-GPU jobs that each grab a single freed GPU.
"""
from __future__ import annotations

import contextlib
import time

from arc.gpu_lease import CAP, gpu_lease, in_use


@contextlib.contextmanager
def lease_whole(gpus: int, label: str, wait_s: float = 6 * 3600):
    """Take all `gpus` in ONE atomic lease (arc.gpu_lease is atomic under its file lock).

    The earlier version checked for room, then took 1-GPU leases one by one; a 1-GPU job could slip in between,
    leaving a 4-GPU job holding 3 idle GPUs while it waited for the 4th (seen 2026-12-02 02:16). Atomic acquisition
    holds nothing until everything fits.
    """
    with gpu_lease(gpus, label, wait_s=wait_s, poll_s=5):
        yield
