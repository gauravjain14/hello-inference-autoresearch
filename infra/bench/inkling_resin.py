"""Modal app arc-bench-inkling: our engine (ARC_RESIN_SRC, default this tree) on Inkling-2-Mini, 1x H200."""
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
app = modal.App("arc-bench-inkling")
TIER_MIB = int(float(os.environ.get("ARC_BENCH_HOST_TIER_GB") or 0) * 1024)  # a setting's host prefix tier (launch.py)
image = R.image.add_local_dir(HERE, BENCH, ignore=["**/__pycache__", "**/*.pyc"])
REPO, REV = "thinkingmachines/Inkling-2-Mini", "ed40e7da625f594fc9c4990f5f66be24873c22d7"
# the settings of runs/lane-i-qual-r1-1202-172208 (Inkling's GSM8K 0.945), context cut to 131,072 as vLLM's here
ENGINE = {"context": 131072, "max_batch": 64, "chunk": 8192, "gmu": 0.9, "prefix_cache": True, "enable_overlap": True,
          "draft_tokens": 7}


@app.function(image=image, gpu="H200", cpu=8, memory=(65536 + TIER_MIB, 196608 + TIER_MIB), timeout=3 * 3600,
              volumes=R.VOLUMES)
def resin_inkling(tag: str, plan: list[dict], stop: int, engine: dict | None = None, env: dict | None = None) -> dict:
    """`engine`: overrides of ENGINE (a named setting's engine config and decode turns); `env`: the setting's switches,
    set in the worker's environment before the engine starts (some are read once, at start)."""
    sys.path.insert(0, f"{R.LIVE}/resin_deploy")
    sys.path.insert(0, R.LIB)
    from deploy.jit_cache import ensure_kernel_cache_dirs, install_flashinfer_hash_cache, scope_host_object_caches

    scope_host_object_caches(R.KERNEL_MOUNT)
    ensure_kernel_cache_dirs()
    install_flashinfer_hash_cache()
    t0 = time.time()
    out_dir = f"{R.RESULTS}/bench/runs/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    cfg = {"out_dir": out_dir, "engine": {**ENGINE, **(engine or {})}, "checkpoint": R._snapshot(REPO, REV),
           "stop": stop, "plan": plan, "suite": f"{R.RESULTS}/bench/suite/inkling.json"}
    Path(f"{out_dir}/worker_config.json").write_text(json.dumps(cfg))
    meta = {"tag": tag, "gpus": R._gpu_names(), "config": cfg, "env": dict(env or {}),
            "suite": json.load(open(f"{R.RESULTS}/bench/suite/inkling.info.json"))["sha256"]}
    log = open(f"{out_dir}/worker.log", "a", buffering=1)
    proc = subprocess.Popen([R.VENV_PY, f"{BENCH}/inkling_worker.py", "--config", f"{out_dir}/worker_config.json"],
                            stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **{k: str(v) for k, v in (env or {}).items()}},
                            cwd="/tmp", start_new_session=True)
    seen = 0
    try:
        while proc.poll() is None:
            time.sleep(10)
            n = len(Path(f"{out_dir}/progress").read_text().split()) if Path(f"{out_dir}/progress").exists() else 0
            if n != seen:
                seen = n
                print(f"[bench] {n} of {len(plan)} benchmarks done at {time.time() - t0:.0f} s", flush=True)
                R.results_volume.commit()
    finally:
        R._stop(proc)
        log.close()
        try:
            meta["worker"] = json.loads(Path(f"{out_dir}/worker.json").read_text())
        except (OSError, json.JSONDecodeError):
            meta["error"] = "no worker.json"
        meta["log_tail"] = Path(f"{out_dir}/worker.log").read_text(errors="replace")[-3000:]
        meta["minutes"] = round((time.time() - t0) / 60, 2)
        json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=1, default=str)
        R.kernel_volume.commit()
        R.results_volume.commit()
    return meta


@app.function(image=image, gpu="H200", cpu=8, memory=(65536 + TIER_MIB, 196608 + TIER_MIB), timeout=3600,
              volumes=R.VOLUMES)
def speed_check(tag: str, questions: int = 640) -> dict:
    """Our Inkling engine, 64 rows: drafter off and on (prefix cache off, GSM8K), then a profile of one decode step."""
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
    plan = [("drafter-off", 0, "timed"), ("drafter-on", 7, "timed"), ("profile-off", 0, "profile")]
    for name, draft, mode in plan:
        cfg = {"name": name, "draft": draft, "batch": 64, "mode": mode, "checkpoint": ckpt, "questions": questions,
               "suite": f"{R.RESULTS}/bench/suite/inkling.json", "out": f"{out_dir}/{name}.json"}
        Path(f"{out_dir}/{name}.config.json").write_text(json.dumps(cfg))
        t = time.time()
        p = subprocess.Popen([R.VENV_PY, f"{BENCH}/inkling_speed_worker.py", "--config", f"{out_dir}/{name}.config.json"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/tmp",
                             env={**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "") + f":{R.LIB}"})
        for line in p.stdout:
            if line.startswith("[check]"):
                print(line.rstrip()[:3000], flush=True)
        p.wait()
        try:
            res["configs"][name] = json.load(open(f"{out_dir}/{name}.json"))
        except (OSError, json.JSONDecodeError):
            res["configs"][name] = {"error": f"no result, exit {p.returncode}"}
        res["configs"][name]["minutes"] = round((time.time() - t) / 60, 2)
        R.results_volume.commit()
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(f"{out_dir}/check.json", "w"), indent=1, default=str)
    R.kernel_volume.commit()
    R.results_volume.commit()
    return res


@app.function(image=image, gpu="H200", cpu=8, memory=(65536, 196608), timeout=3600, volumes=R.VOLUMES)
def accept_check(tag: str, prompts: str, target: str, engine: dict, temperatures: list[float], n: int = 32,
                 max_tokens: int = 256, estimate: bool = True, rules: list[str] | None = None) -> dict:
    """The drafter's acceptance length at each temperature on the fixed benchmark's own request prompts
    (inkling_accept_worker.py; docs/inkling_acceptance.md): one engine with a named setting's config, the same requests
    at each temperature in turn. With `rules` (verification rules: "exact", "rejection"), one engine per rule in turn
    (RESIN_SPEC_VERIFY in its environment), and the replies compared rule against rule: identical at temperature 0 is
    the check that rejection sampling leaves greedy decoding unchanged."""
    sys.path.insert(0, f"{R.LIVE}/resin_deploy")
    sys.path.insert(0, R.LIB)
    from deploy.jit_cache import ensure_kernel_cache_dirs, install_flashinfer_hash_cache, scope_host_object_caches
    scope_host_object_caches(R.KERNEL_MOUNT)
    ensure_kernel_cache_dirs()
    install_flashinfer_hash_cache()
    t0 = time.time()
    out_dir = f"{R.RESULTS}/bench/runs/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    R.results_volume.reload()
    runs = {}
    for rule in rules or [None]:
        name = f"accept-{rule}" if rule else "accept"
        cfg = {"checkpoint": R._snapshot(REPO, REV), "engine": engine, "prompts": prompts, "target": target, "n": n,
               "max_tokens": max_tokens, "temperatures": temperatures, "out": f"{out_dir}/{name}.json",
               "estimate": estimate}
        Path(f"{out_dir}/{name}.config.json").write_text(json.dumps(cfg))
        env = {**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "") + f":{R.LIB}"}
        if rule:
            env["RESIN_SPEC_VERIFY"] = rule
        p = subprocess.Popen([R.VENV_PY, f"{BENCH}/inkling_accept_worker.py", "--config",
                              f"{out_dir}/{name}.config.json"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/tmp", env=env)
        tail = []
        for line in p.stdout:
            tail = (tail + [line.rstrip()])[-60:]
            if line.startswith("[accept]"):
                print(f"[{rule or 'default'}] {line.rstrip()[:3000]}", flush=True)
        p.wait()
        try:
            res = json.load(open(f"{out_dir}/{name}.json"))
        except (OSError, json.JSONDecodeError):
            res = {"error": f"no result, exit {p.returncode}", "log_tail": "\n".join(tail)[-3000:]}
        res.update(config=cfg)
        runs[rule] = res
        R.results_volume.commit()
    if rules is None:
        res = runs[None]
    else:
        res = {"runs": runs, "compare": compare_rules(runs)}
    res.update(tag=tag, gpus=R._gpu_names(), minutes=round((time.time() - t0) / 60, 2))
    R.results_volume.commit()
    R.kernel_volume.commit()
    return res


def compare_rules(runs: dict) -> dict:
    """Reply by reply, at each temperature, how many replies are identical across the rules' runs (by sha256), and each
    rule's acceptance length."""
    temps = sorted({t for r in runs.values() for t in (r.get("temperatures") or {}) if "eager" not in t})
    out = {}
    for t in temps:
        shas = {rule: (r.get("temperatures") or {}).get(t, {}).get("reply_sha256") for rule, r in runs.items()}
        ref = next(iter(shas.values()))
        same = sum(all(s and ref and s[i] == ref[i] for s in shas.values()) for i in range(len(ref or [])))
        out[t] = {"replies": len(ref or []), "identical": same,
                  "acceptance_length": {rule: (r.get("temperatures") or {}).get(t, {}).get("acceptance_length")
                                        for rule, r in runs.items()}}
    return out


@app.function(image=image, gpu="H200", cpu=8, memory=(65536, 196608), timeout=3600, volumes=R.VOLUMES)
def far_check(tag: str, prompts: str, target: str, engine: dict, lengths: list[int], modes: list[str]) -> dict:
    """Far loop and FAR_FA against the single loop through the serving path (inkling_far_check_worker.py)."""
    sys.path.insert(0, f"{R.LIVE}/resin_deploy")
    sys.path.insert(0, R.LIB)
    from deploy.jit_cache import ensure_kernel_cache_dirs, install_flashinfer_hash_cache, scope_host_object_caches
    scope_host_object_caches(R.KERNEL_MOUNT)
    ensure_kernel_cache_dirs()
    install_flashinfer_hash_cache()
    t0 = time.time()
    out_dir = f"{R.RESULTS}/bench/runs/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    R.results_volume.reload()
    cfg = {"checkpoint": R._snapshot(REPO, REV), "engine": engine, "prompts": prompts, "target": target,
           "lengths": lengths, "modes": modes, "out": f"{out_dir}/far_check.json"}
    Path(f"{out_dir}/far_check.config.json").write_text(json.dumps(cfg))
    p = subprocess.Popen([R.VENV_PY, f"{BENCH}/inkling_far_check_worker.py", "--config", f"{out_dir}/far_check.config.json"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/tmp",
                         env={**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "") + f":{R.LIB}"})
    tail = []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-60:]
        if line.startswith("[far-check]"):
            print(line.rstrip()[:4000], flush=True)
    p.wait()
    try:
        res = json.load(open(f"{out_dir}/far_check.json"))
    except (OSError, json.JSONDecodeError):
        res = {"error": f"no result, exit {p.returncode}", "log_tail": "\n".join(tail)[-3000:]}
    res.update(tag=tag, gpus=R._gpu_names(), minutes=round((time.time() - t0) / 60, 2), config=cfg)
    R.results_volume.commit()
    R.kernel_volume.commit()
    return res
