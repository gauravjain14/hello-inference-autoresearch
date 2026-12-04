"""Job `dry` (CPU only, no model): a job that only takes time, through the same path as every job (infra/launcher/job.py
`_call`, a detached app, its outputs on the arc-results volume as it runs). It proves on a CPU what a GPU job relies on:
kill the driver mid-run, the app goes on, and another driver collects the result (--attach), from Modal or the volume.

App name, timeout: env ARC_JOB_APP / ARC_JOB_TIMEOUT (set by infra.launcher.job before import).
"""
from __future__ import annotations

import os
import time

import modal

from infra.launcher import outbox

app = modal.App(os.environ.get("ARC_JOB_APP", "arc-run-dev-dry"))
results = modal.Volume.from_name("neon-arc-results", create_if_missing=True, version=2)
image = modal.Image.debian_slim(python_version="3.12")
if os.environ.get("ARC_DRY_FAIL_IMPORT") == "1":  # the startup watchdog's check: this image's containers fail at import
    image = image.env({"ARC_DRY_FAIL_IMPORT": "1"})
if os.environ.get("ARC_DRY_FAIL_IMPORT") == "1" and not modal.is_local():
    raise ImportError("planted: this container fails at import (the startup watchdog's check)")
TIMEOUT = int(os.environ.get("ARC_JOB_TIMEOUT", "900"))
EVERY_S = 20  # a short job: its progress is committed often enough to be seen during it


@app.function(image=image, cpu=1, memory=1024, timeout=TIMEOUT, volumes={"/results": results})
@outbox.durable(results, "/results", every_s=EVERY_S)
def dry(seconds: int, step_s: int = 10, big_mb: int = 0) -> dict:
    """`seconds` of steps; each adds a point and a file, as a load adds its point and its harness files. big_mb: a file
    of that size in the job's folder, only in the volume (as aiperf's server export, over loadgen.collect's 60 MB)."""
    t0 = time.time()
    import hashlib
    report: dict = {"points": [], "files": {}, "seconds": seconds,  # which code ran: this module as it was uploaded
                    "code_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    outbox.watch(report)
    log = "/tmp/dry.log"
    outbox.mirror(log)
    work = "/tmp/dry"
    os.makedirs(work, exist_ok=True)
    outbox.mirror_dir(work)
    if big_mb:
        with open(f"{work}/big.bin", "wb") as fh:
            for _ in range(big_mb):
                fh.write(os.urandom(1 << 20))
    n = 0
    while time.time() - t0 < seconds:
        time.sleep(min(step_s, max(0.0, seconds - (time.time() - t0))))
        n += 1
        at = round(time.time() - t0, 1)
        report["points"].append({"step": n, "at_s": at})
        report["files"][f"step-{n}.txt"] = f"step {n} at {at} s\n".encode()
        with open(f"{work}/steps.jsonl", "a") as fh:
            fh.write(f'{{"step": {n}, "at_s": {at}}}\n')
        with open(log, "a") as fh:
            fh.write(f"step {n} at {at} s\n")
        print(f"[dry] step {n} at {at} s", flush=True)
    report["minutes"] = round((time.time() - t0) / 60, 2)
    return report
