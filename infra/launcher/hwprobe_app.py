"""Job `hwprobe` (GPU): the bring-up probe (infra/hwprobe.py) on the run's own GPUs: HBM bandwidth, GEMM per dtype,
all-reduce and all-to-all. About 5 minutes. The image carries the torch release the template engine pins
(engine/resin/uv.lock), so the probe measures what the engine's torch can run.

App name, GPU, timeout: env ARC_JOB_APP / ARC_JOB_GPU / ARC_JOB_TIMEOUT (set by infra.launcher.job before import).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TORCH = "torch==2.15.0"  # engine/resin/uv.lock's torch
app = modal.App(os.environ.get("ARC_JOB_APP", "neon-arc-run-dev-hwprobe"))
GPU = os.environ.get("ARC_JOB_GPU", "H200:1")
TIMEOUT = int(os.environ.get("ARC_JOB_TIMEOUT", "1200"))
image = (modal.Image.debian_slim(python_version="3.12").pip_install(TORCH, "numpy")
         .add_local_file(HERE.parent / "hwprobe.py", "/opt/arc/hwprobe.py"))


@app.function(image=image, gpu=GPU, timeout=TIMEOUT)
def probe(quick: bool = False) -> dict:
    out = "/tmp/hwprobe/hwprobe.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    argv = [sys.executable, "/opt/arc/hwprobe.py", "--out", out] + (["--quick"] if quick else [])
    r = subprocess.run(argv, capture_output=True, text=True)
    if r.returncode != 0:
        return {"error": f"probe exited {r.returncode}: {r.stderr[-3000:]}"}
    with open(out) as fh:
        return json.load(fh)


@app.local_entrypoint()
def main(out: str = "hwprobe.json", quick: bool = False):
    """By hand (docs/hardware_bringup.md, "Verification plan"): ARC_JOB_GPU=B200:1 modal run
    infra/launcher/hwprobe_app.py --out runs/hwprobe-b200x1.json"""
    res = probe.remote(quick)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res.get(k) for k in ("device", "hbm", "gemm", "collectives", "error")}, indent=1))
