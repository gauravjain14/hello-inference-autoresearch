"""Modal app arc-bench-ispeed: Inkling-2-Mini speed work on 1x H200 (our engine configurations; vLLM nightly)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

from infra.launcher import resin_app as R

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = "/opt/bench"
REPO, REV = "thinkingmachines/Inkling-2-Mini", "ed40e7da625f594fc9c4990f5f66be24873c22d7"
app = modal.App("arc-bench-ispeed")
image = R.image.add_local_dir(HERE, BENCH, ignore=["**/__pycache__", "**/*.pyc"])


@app.function(image=image, gpu="H200", cpu=8, memory=(65536, 196608), timeout=3600, volumes=R.VOLUMES)
def ours(tag: str, configs: list[dict]) -> dict:
    sys.path.insert(0, f"{R.LIVE}/resin_deploy")
    sys.path.insert(0, R.LIB)
    from deploy.jit_cache import ensure_kernel_cache_dirs, install_flashinfer_hash_cache, scope_host_object_caches
    scope_host_object_caches(R.KERNEL_MOUNT)
    ensure_kernel_cache_dirs()
    install_flashinfer_hash_cache()
    t0 = time.time()
    out_dir = f"{R.RESULTS}/bench/runs/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    ckpt, res = R._snapshot(REPO, REV), {"tag": tag, "gpus": R._gpu_names(), "configs": {}}
    for c in configs:
        name = c["name"]
        d = f"{out_dir}/{name}"
        os.makedirs(d, exist_ok=True)
        cfg = {**c, "checkpoint": ckpt, "suite": f"{R.RESULTS}/bench/suite/inkling.json", "out": f"{d}/result.json"}
        Path(f"{d}/config.json").write_text(json.dumps(cfg))
        t = time.time()
        with open(f"{d}/worker.log", "w") as log:
            p = subprocess.Popen([R.VENV_PY, f"{BENCH}/{c.get('worker', 'ispeed_worker.py')}", "--config", f"{d}/config.json"],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/tmp",
                                 env={**os.environ, **c.get("env", {}),
                                      "PYTHONPATH": os.environ.get("PYTHONPATH", "") + f":{R.LIB}:{BENCH}"})
            tail = []
            for line in p.stdout:
                log.write(line)
                tail = (tail + [line])[-40:]
                if line.startswith("[ispeed]"):
                    print(line.rstrip()[:4000], flush=True)
            p.wait()
        try:
            res["configs"][name] = json.load(open(f"{d}/result.json"))
        except (OSError, json.JSONDecodeError):
            res["configs"][name] = {"error": f"no result, exit {p.returncode}", "tail": "".join(tail)[-3000:]}
            print("".join(tail)[-3000:], flush=True)
        res["configs"][name]["minutes"] = round((time.time() - t) / 60, 2)
        R.results_volume.commit()
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(f"{out_dir}/result.json", "w"), indent=1, default=str)
    R.kernel_volume.commit()
    R.results_volume.commit()
    return res
