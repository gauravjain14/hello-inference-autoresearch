"""Modal app arc-bench-ispeed-vllm: vLLM nightly on Inkling-2-Mini, 1x H200 (its image has no engine sources)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = "/opt/bench"
REPO = "thinkingmachines/Inkling-2-Mini"
NIGHTLY = "vllm/vllm-openai:nightly@sha256:206f242402932fa9b6d1a9f8887a52f0ff591c9764ed6f06177ff211d8b5f02a"
app = modal.App("arc-bench-ispeed-vllm")
vimage = (modal.Image.from_registry(NIGHTLY, setup_dockerfile_commands=[
    "RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version"])
    .entrypoint([])
    .env({"HF_HOME": "/cache/hf", "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "7200"})
    .add_local_dir(HERE, BENCH, ignore=["**/__pycache__", "**/*.pyc"]))
hf = modal.Volume.from_name("arc-hf-cache", version=2)
results = modal.Volume.from_name("arc-results", create_if_missing=True, version=2)


@app.function(image=vimage, gpu="H200", cpu=8, memory=(65536, 196608), timeout=3600,
              volumes={"/cache": hf, "/results": results})
def vllm(tag: str, loads: list[dict], drafter: bool, stop: int, max_seqs: int = 64, prefix: bool = False,
         extra_args: list[str] | None = None, env: dict | None = None) -> dict:
    """vLLM nightly, the serve arguments of the earlier reference; drafter = its published DSpark, 7 tokens."""
    sys.path.insert(0, BENCH)
    import ispeed_client
    from huggingface_hub import snapshot_download
    t0 = time.time()
    out_dir = f"/results/bench/runs/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    gsm = json.load(open("/results/bench/suite/inkling.json"))["gsm8k"]
    argv = ["vllm", "serve", snapshot_download(REPO, local_files_only=True), "--served-model-name", REPO, "--port", "8000",
            "--tensor-parallel-size", "1", "--max-model-len", "131072", "--max-logprobs", "20",
            "--gpu-memory-utilization", "0.90", "--max-num-seqs", str(max_seqs), "--disable-uvicorn-access-log",
            *([] if prefix else ["--no-enable-prefix-caching"]), *(extra_args or [])]
    if drafter:
        argv += ["--speculative-config",
                 '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}']
    res = {"tag": tag, "argv": argv[2:], "drafter": drafter, "loads": []}
    log_path = f"{out_dir}/server.log"
    proc = subprocess.Popen(argv, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
    try:
        res["ready_s"] = round(ispeed_client.ready(proc, log_path))
        print(f"[ispeed] vllm ready {res['ready_s']} s", flush=True)
        ispeed_client.load(gsm[-8:], 4, REPO, stop)
        for ld in loads:
            rows = gsm[ld.get("skip", 0): ld.get("skip", 0) + ld["questions"]]
            if ld.get("max_tokens"):
                rows = [{**r, "max_tokens": ld["max_tokens"]} for r in rows]
            res["loads"].append(ispeed_client.load(rows, ld["conc"], REPO, stop))
            print(f"[ispeed] vllm drafter={drafter} {json.dumps(res['loads'][-1])}", flush=True)
            json.dump(res, open(f"{out_dir}/result.json", "w"), indent=1)
            results.commit()
    except BaseException as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:3000]
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
    res["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(res, open(f"{out_dir}/result.json", "w"), indent=1)
    results.commit()
    return res


@app.function(image=vimage, gpu="H200", cpu=8, memory=(65536, 196608), timeout=3600,
              volumes={"/cache": hf, "/results": results})
def vllm_both(tag: str, loads: list[dict], stop: int, order: list[bool], max_seqs: int = 64) -> dict:
    """The same loads with the drafter off and on, one server after the other on one GPU."""
    return {"tag": tag, **{f"drafter_{'on' if d else 'off'}": vllm.local(f"{tag}-{'on' if d else 'off'}", loads, d, stop, max_seqs)
                           for d in order}}


def _kernel_table(trace_dir: str, top: int = 70) -> dict:
    """GPU jobs of the newest worker trace: time, number, and the wall time they span."""
    import glob
    import gzip
    files = sorted((f for f in glob.glob(f"{trace_dir}/**/*.json*", recursive=True) if not f.endswith(".done")), key=os.path.getsize)
    by: dict[str, list[float]] = {}
    spans, mem = [], 0
    for path in files[-1:]:
        data = json.load(gzip.open(path, "rt") if path.endswith("gz") else open(path))
        for e in data["traceEvents"]:
            if e.get("ph") != "X":
                continue
            if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
                s = by.setdefault(e["name"][:160], [0.0, 0])
                s[0] += e["dur"]
                s[1] += 1
                spans.append((e["ts"], e["ts"] + e["dur"]))
                mem += e.get("cat") != "kernel"
    rows = sorted(({"name": k, "us": round(v[0], 1), "calls": v[1]} for k, v in by.items()), key=lambda r: -r["us"])
    return {"files": [os.path.basename(f) for f in files], "jobs": len(spans), "busy_us": round(sum(b - a for a, b in spans), 1),
            "span_us": round(max((b for _, b in spans), default=0) - min((a for a, _ in spans), default=0), 1), "kernels": rows[:top]}


@app.function(image=vimage, gpu="H200", cpu=8, memory=(65536, 196608), timeout=3600,
              volumes={"/cache": hf, "/results": results})
def vllm_profile(tag: str, stop: int, users: list[int], modes: list[str]) -> dict:
    """vLLM's own GPU jobs per step, drafter on. Mode "graphs": as served (a replayed graph may show as one job or as
    its kernels). Mode "eager": no CUDA graphs, so every kernel has its own line."""
    sys.path.insert(0, BENCH)
    import threading
    import urllib.request
    import ispeed_client
    from huggingface_hub import snapshot_download
    out_dir = f"/results/bench/runs/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    gsm = json.load(open("/results/bench/suite/inkling.json"))["gsm8k"]
    res = {"tag": tag}

    def post(path):
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:8000/{path}", data=b"", method="POST"), timeout=600).read()

    for mode in modes:
        trace = f"/tmp/trace-{mode}"
        argv = ["vllm", "serve", snapshot_download(REPO, local_files_only=True), "--served-model-name", REPO, "--port", "8000",
                "--tensor-parallel-size", "1", "--max-model-len", "131072", "--gpu-memory-utilization", "0.90",
                "--max-num-seqs", "64", "--disable-uvicorn-access-log", "--no-enable-prefix-caching",
                "--speculative-config", '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}',
                "--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": trace,
                                                 "torch_profiler_with_stack": False}),
                *(["--enforce-eager"] if mode == "eager" else [])]
        log_path = f"{out_dir}/server-{mode}.log"
        proc = subprocess.Popen(argv, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env={**os.environ})
        try:
            ispeed_client.ready(proc, log_path)
            ispeed_client.load(gsm[-8:], 4, REPO, stop)
            for n in users:
                rows = [{**gsm[300 + i], "max_tokens": 400} for i in range(n)]
                load = threading.Thread(target=lambda: ispeed_client.load(rows, n, REPO, stop))
                load.start()
                time.sleep(1.0 if mode == "graphs" else 1.5)
                post("start_profile")
                time.sleep(0.6 if mode == "graphs" else 2.5)
                post("stop_profile")
                load.join()
                time.sleep(3)
                res[f"{mode}_{n}"] = _kernel_table(trace)
                for f in __import__("glob").glob(f"{trace}/**/*.json*", recursive=True):
                    os.rename(f, f + f".u{n}.done")
                json.dump(res, open(f"{out_dir}/profile.json", "w"), indent=1)
                results.commit()
                k = res[f"{mode}_{n}"]
                print(f"[ispeed] vllm {mode} users={n}: jobs {k['jobs']} busy {k['busy_us']} us span {k['span_us']} us", flush=True)
        except BaseException as e:  # noqa: BLE001
            res[f"{mode}_error"] = f"{type(e).__name__}: {e}"[:2000]
            print(f"[ispeed] vllm {mode} ERROR {res[f'{mode}_error'][:600]}", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
    return res


@app.function(image=vimage, gpu="H200", cpu=8, memory=(65536, 196608), timeout=3600,
              volumes={"/cache": hf, "/results": results})
def vllm_target(tag: str, loads: list[dict], stop: int, users: list[int]) -> dict:
    """The speeds to beat (drafter on), then vLLM's own GPU jobs per step, on one GPU."""
    res = {"tag": tag, "loads": vllm.local(f"{tag}-loads", loads, True, stop, 64)}
    res["profile"] = vllm_profile.local(f"{tag}-profile", stop, users, ["eager"])
    return res
