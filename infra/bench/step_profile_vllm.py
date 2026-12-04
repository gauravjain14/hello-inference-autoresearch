"""Modal app arc-bench-step-vllm: one 8,192-token prompt-reading step of Inkling-2-Mini on vLLM, kernel by kernel.

vLLM nightly as the fixed benchmark serves it (the image by digest, arc/fixed_bench_run.REF_IMAGES; the serve arguments
of infra/launcher/vllm_app._serve with the benchmark's: max-model-len 1,048,576, max-logprobs 20, GPU memory 0.90,
max-num-seqs 32, prefix caching on, the published DSpark drafter at 7 tokens; vLLM's default 8,192 batched tokens), with
its torch profiler. For each depth D: one request of D + 8,192 tokens and one of D tokens, each alone under the
profiler, each starting with its own salt so neither reuses the other's prefix; vLLM reads both in 8,192-token steps, so
the first's kernels minus the second's are the step that reads 8,192 tokens at D tokens of history (both end with the
same sampling and draft step). The prompts are the profile job's own (its prompt file on the volume: the same
benchmark text our engine read), sliced to length.

    /home/gaurav/anaconda3/bin/python infra/bench/step_profile_vllm.py <tag> <prompt file on the volume> 16384,81920
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import modal

NIGHTLY = "vllm/vllm-openai:nightly@sha256:206f242402932fa9b6d1a9f8887a52f0ff591c9764ed6f06177ff211d8b5f02a"
REPO = "thinkingmachines/Inkling-2-Mini"
CHUNK = 8192
app = modal.App("arc-bench-step-vllm")
vimage = (modal.Image.from_registry(NIGHTLY, setup_dockerfile_commands=[
    "RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version"])
    .entrypoint([])
    .env({"HF_HOME": "/cache/hf", "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "7200"}))
hf = modal.Volume.from_name("arc-hf-cache", version=2)
results = modal.Volume.from_name("arc-results", create_if_missing=True, version=2)
KEEP_DURATIONS = ("attention", "attn", "flash", "fwd")  # kernels whose every launch time is kept (full vs local calls)


def kernel_table(files: list[str]) -> dict:
    """GPU kernels, copies and fills of these trace files: per name the total microseconds and launches; every
    launch's microseconds for attention kernels."""
    import gzip
    by: dict[str, dict] = {}
    spans = []
    for path in files:
        data = json.load(gzip.open(path, "rt") if path.endswith("gz") else open(path))
        for e in data.get("traceEvents", []):
            if e.get("ph") != "X" or e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
                continue
            name = e["name"][:200]
            s = by.setdefault(name, {"us": 0.0, "calls": 0, "cat": e.get("cat")})
            s["us"] += e["dur"]
            s["calls"] += 1
            if any(k in name.lower() for k in KEEP_DURATIONS):
                s.setdefault("durations_us", []).append(round(e["dur"], 1))
            spans.append((e["ts"], e["ts"] + e["dur"]))
    spans.sort()
    busy, end = 0.0, None
    for a, b in spans:  # the union of GPU intervals
        if end is None or a > end:
            busy += b - a
            end = b
        elif b > end:
            busy += b - end
            end = b
    return {"kernels": by, "jobs": len(spans), "busy_us": round(busy, 1),
            "span_us": round((spans[-1][1] - spans[0][0]) if spans else 0.0, 1)}


@app.function(image=vimage, gpu="H200", cpu=8, memory=(65536, 196608), timeout=3600,
              volumes={"/cache": hf, "/results": results})
def step_profile(tag: str, prompt_file: str, depths: list[int], target: str | None = None) -> dict:
    import glob
    import random
    import urllib.request

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    path = snapshot_download(REPO, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    out_dir = f"/results/bench/runs/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    trace = "/tmp/trace"
    picks = json.load(open(prompt_file))["targets"]
    need = max(depths) + CHUNK
    key = target or next((k for k in sorted(picks, key=int) if int(k) >= need), None)
    if key is None:
        raise ValueError(f"no prompt of at least {need} tokens in {prompt_file} ({sorted(picks, key=int)})")
    text_ids = picks[key][0]["ids"]
    argv = ["vllm", "serve", path, "--served-model-name", REPO, "--port", "8000", "--tensor-parallel-size", "1",
            "--max-model-len", "1048576", "--max-logprobs", "20", "--gpu-memory-utilization", "0.90",
            "--disable-uvicorn-access-log", "--max-num-seqs", "32",
            "--speculative-config", '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}',
            "--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": trace,
                                             "torch_profiler_with_stack": False})]
    res = {"tag": tag, "argv": argv[2:], "image": NIGHTLY, "prompt_file": prompt_file, "prompt_target": key,
           "chunk": CHUNK, "depths": {}}
    log_path = f"{out_dir}/server.log"
    proc = subprocess.Popen(argv, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env={**os.environ})

    def call(path_: str, body: dict | None = None, timeout: float = 1800):
        data = json.dumps(body).encode() if body is not None else b""
        req = urllib.request.Request(f"http://127.0.0.1:8000/{path_}", data=data, method="POST",
                                     headers={"Content-Type": "application/json"} if body is not None else {})
        return urllib.request.urlopen(req, timeout=timeout).read()

    def ids(n: int, salt: int) -> list[int]:
        head = tok.encode(f"Request {salt}-{random.randrange(10**9)}. ", add_special_tokens=False)
        return (head + text_ids)[:n]

    def ask(n: int, salt: int) -> dict:
        body = {"model": REPO, "prompt": ids(n, salt), "max_tokens": 1, "temperature": 0}
        t = time.perf_counter()
        out = json.loads(call("v1/completions", body))
        return {"tokens": n, "wall_s": round(time.perf_counter() - t, 3), "usage": out.get("usage")}

    def profiled(n: int, salt: int) -> dict:
        before = set(glob.glob(f"{trace}/**/*.json*", recursive=True))
        call("start_profile")
        got = ask(n, salt)
        call("stop_profile")
        deadline, files, sizes = time.time() + 600, [], None
        while time.time() < deadline:  # the trace is written after stop: wait until it is there and stops growing
            files = sorted(set(glob.glob(f"{trace}/**/*.json*", recursive=True)) - before)
            now = [os.path.getsize(f) for f in files]
            if files and now == sizes:
                break
            sizes = now
            time.sleep(5)
        for f in files:
            subprocess.run(["cp", f, f"{out_dir}/{n}-{os.path.basename(f)}"])
        return {**got, "files": [os.path.basename(f) for f in files], **kernel_table(files)}

    try:
        deadline = time.time() + 7200
        while time.time() < deadline:  # ready: /health answers
            if proc.poll() is not None:
                raise RuntimeError(f"vllm exited {proc.returncode}; see {log_path}")
            try:
                urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5).read()
                break
            except Exception:  # noqa: BLE001
                time.sleep(5)
        res["ready_s"] = round(time.time() - (deadline - 7200))
        for i, n in enumerate((4096, CHUNK + 4096, 2 * CHUNK)):  # compile and warm every prompt-reading shape first
            res.setdefault("warm", []).append(ask(n, 900 + i))
        for d in depths:
            longer = profiled(d + CHUNK, 2 * d + 1)
            shorter = profiled(d, 2 * d + 2)
            step = {}
            for name in set(longer["kernels"]) | set(shorter["kernels"]):
                a, b = longer["kernels"].get(name, {}), shorter["kernels"].get(name, {})
                step[name] = {"us": round(a.get("us", 0.0) - b.get("us", 0.0), 1),
                              "calls": a.get("calls", 0) - b.get("calls", 0), "cat": a.get("cat") or b.get("cat")}
            res["depths"][str(d)] = {"longer": {k: v for k, v in longer.items() if k != "kernels"},
                                     "shorter": {k: v for k, v in shorter.items() if k != "kernels"},
                                     "longer_kernels": longer["kernels"], "shorter_kernels": shorter["kernels"],
                                     "step": dict(sorted(step.items(), key=lambda kv: -kv[1]["us"]))}
            json.dump(res, open(f"{out_dir}/step_profile.json", "w"), indent=1)
            results.commit()
            print(f"[step] depth {d}: longer busy {longer['busy_us'] / 1e3:.1f} ms, shorter {shorter['busy_us'] / 1e3:.1f} ms,"
                  f" step {(longer['busy_us'] - shorter['busy_us']) / 1e3:.1f} ms", flush=True)
    except BaseException as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:2000]
        print(f"[step] ERROR {res['error'][:800]}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        try:
            res["server_log_tail"] = open(log_path).read()[-6000:]
        except OSError:
            pass
        json.dump(res, open(f"{out_dir}/step_profile.json", "w"), indent=1)
        results.commit()
    return res


def main(argv: list[str]) -> int:
    """Under a launch-class GPU lease (arc.gpu_lease), one H200: the result to runs/<run>/jobs/<tag>.result.json."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from arc.gpu_lease import gpu_lease
    tag, prompt_file, depths = argv[0], argv[1], [int(x) for x in argv[2].split(",")]
    out = argv[3] if len(argv) > 3 else f"{tag}.result.json"
    with gpu_lease(1, f"lane-bench-step-vllm-{tag}", wait_s=6 * 3600, poll_s=15, priority="launch"):
        with modal.enable_output(), app.run():
            res = step_profile.remote(tag, prompt_file, depths)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"[step] {out}: {', '.join(f'{d}: ' + str(v.get('longer', {}).get('busy_us')) for d, v in res.get('depths', {}).items())}"
          + (f" ERROR {res['error'][:300]}" if res.get("error") else ""), flush=True)
    return 0 if not res.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
