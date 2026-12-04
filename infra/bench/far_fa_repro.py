"""Modal app arc-bench-far-fa-repro: several Inkling engines in one process with FAR_FA (the far-check's farfa segfault
in cuGraphLaunch, 2026-12-04), our engine (ARC_RESIN_SRC), 1x H200.

    ARC_RESIN_SRC=<tree> python infra/bench/far_fa_repro.py <tag> far,farfa,farfa,farfa <prompt tokens>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from infra.launcher import resin_app as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = "/opt/bench"
app = modal.App("arc-bench-far-fa-repro")
image = R.image.add_local_dir(HERE, BENCH, ignore=["**/__pycache__", "**/*.pyc"])
REPO, REV = "thinkingmachines/Inkling-2-Mini", "ed40e7da625f594fc9c4990f5f66be24873c22d7"


@app.function(image=image, gpu="H200", cpu=8, memory=(65536, 196608), timeout=3600, volumes=R.VOLUMES)
def repro(tag: str, modes: list[str], prompt_tokens: int, prompt_file: str | None = None, target: str | None = None,
          request: int = 0, env: dict | None = None) -> dict:
    sys.path.insert(0, f"{R.LIVE}/resin_deploy")
    sys.path.insert(0, R.LIB)
    from deploy.jit_cache import ensure_kernel_cache_dirs, install_flashinfer_hash_cache, scope_host_object_caches
    scope_host_object_caches(R.KERNEL_MOUNT)
    ensure_kernel_cache_dirs()
    install_flashinfer_hash_cache()
    out_dir = f"{R.RESULTS}/bench/runs/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    cfg = {"checkpoint": R._snapshot(REPO, REV), "modes": modes, "prompt_tokens": prompt_tokens,
           "prompt_file": prompt_file, "target": target, "request": request, "env": env or {},
           "engine": {"context": 1048576, "max_batch": 32, "chunk": 8192, "draft_tokens": 7, "gmu": 0.9}}
    Path(f"{out_dir}/config.json").write_text(json.dumps(cfg))
    t0 = time.time()
    p = subprocess.Popen([R.VENV_PY, f"{BENCH}/far_fa_repro_worker.py", f"{out_dir}/config.json"], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, cwd="/tmp",
                         env={**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "") + f":{R.LIB}",
                              "PYTHONFAULTHANDLER": "1"})
    lines = []
    for line in p.stdout:
        lines.append(line.rstrip())
        if line.startswith("[repro]") or "Fatal Python" in line or "File \"" in line:
            print(line.rstrip()[:2000], flush=True)
    p.wait()
    import glob
    cores = sorted(glob.glob("/tmp/arc-cudacore*"))
    if cores:  # CUDA_ENABLE_COREDUMP_ON_EXCEPTION: the faulting kernel, its launch and the error from the GPU core dump
        for core in cores[:2]:
            q = subprocess.run(["cuda-gdb", "-batch", "-ex", "set pagination off", "-ex", f"target cudacore {core}",
                                "-ex", "info cuda kernels", "-ex", "bt", "-ex", "info cuda devices"],
                               capture_output=True, text=True, timeout=900)
            lines += [f"[cudacore] {core}"] + (q.stdout + q.stderr).splitlines()[-80:]
            print("\n".join(lines[-80:]), flush=True)
    res = {"tag": tag, "rc": p.returncode, "minutes": round((time.time() - t0) / 60, 2), "modes": modes,
           "progress": [x for x in lines if x.startswith("[repro]")], "tail": "\n".join(lines[-150:])}
    Path(f"{out_dir}/result.json").write_text(json.dumps(res, indent=1))
    R.results_volume.commit()
    return res


def main(argv: list[str]) -> int:
    from arc.gpu_lease import gpu_lease
    tag, modes, tokens = argv[0], argv[1].split(","), int(argv[2])
    prompt_file, target = (argv[3], argv[4]) if len(argv) > 4 else (None, None)
    with gpu_lease(1, f"lane-bench-far-fa-repro-{tag}", wait_s=4 * 3600, poll_s=15, priority="launch"):
        with modal.enable_output(), app.run():
            res = repro.remote(tag, modes, tokens, prompt_file, target,
                               env=json.loads(os.environ.get("ARC_REPRO_ENV", "{}")))
    out = f"/home/gaurav/Work/Compilers/autoresearch-claude/state/far_fa_repro-{tag}.json"
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("rc", "minutes", "progress")}, indent=1))
    print(res["tail"][-4000:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
