"""Modal app arc-bench: question sets (CPU), vLLM for both models, our engine on Inkling, and grading (CPU).

Our engine on DeepSeek runs from the launch candidate's own tree (infra/bench/dsv41_resin.py on branch lane-bench-lc).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = "/opt/bench"
NIGHTLY = "vllm/vllm-openai:nightly@sha256:206f242402932fa9b6d1a9f8887a52f0ff591c9764ed6f06177ff211d8b5f02a"
V033 = "vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e"
INKLING, INKLING_REV = "thinkingmachines/Inkling-2-Mini", "ed40e7da625f594fc9c4990f5f66be24873c22d7"
DSV41 = "deepseek-ai/DeepSeek-V4.1-Flash"
IGN = ["**/__pycache__", "**/*.pyc"]

app = modal.App("neon-arc-bench")
hf = modal.Volume.from_name("arc-hf-cache", version=2)
results = modal.Volume.from_name("neon-arc-results", create_if_missing=True, version=2)
VOLS = {"/cache": hf, "/results": results}


def _vllm(tag: str) -> modal.Image:
    return (modal.Image.from_registry(tag, setup_dockerfile_commands=[
        "RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version"])
        .entrypoint([])
        .env({"HF_HOME": "/cache/hf", "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "7200"})
        .add_local_dir(HERE, BENCH, ignore=IGN))


nightly, v033 = _vllm(NIGHTLY), _vllm(V033)
cpu_image = (modal.Image.debian_slim(python_version="3.12").pip_install("datasets==3.6.0", "math-verify==0.8.0", "numpy")
             .add_local_dir(HERE, BENCH, ignore=IGN))


@app.function(image=cpu_image, cpu=2, memory=8192, timeout=1800, volumes={"/results": results})
def fetch() -> dict:
    """Public question sets to the results volume (no token)."""
    from datasets import load_dataset
    d = "/results/bench/data"
    os.makedirs(d, exist_ok=True)
    src = {"math500": ("HuggingFaceH4/MATH-500", None, "test"), "mmlu_pro": ("TIGER-Lab/MMLU-Pro", None, "test"),
           "humaneval": ("openai/openai_humaneval", None, "test"), "gsm8k_train": ("openai/gsm8k", "main", "train"),
           "gsm8k_test": ("openai/gsm8k", "main", "test")}
    out = {}
    for name, (repo, cfg, split) in src.items():
        ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
        with open(f"{d}/{name}.jsonl", "w") as f:
            for r in ds:
                f.write(json.dumps(r) + "\n")
        out[name] = {"repo": repo, "split": split, "rows": len(ds), "fingerprint": ds._fingerprint,
                     "revision": str(list(ds.info.download_checksums or {})[:1])[:200]}
    json.dump(out, open(f"{d}/sources.json", "w"), indent=1)
    results.commit()
    return out


def _snapshot(repo: str) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, local_files_only=True)


@app.function(image=nightly, cpu=4, memory=16384, timeout=1800, volumes=VOLS)
def render_inkling(instruction: str) -> dict:
    """Inkling's own chat template, no reasoning effort sent (the template's default), as in the earlier runs."""
    sys.path.insert(0, BENCH)
    import render
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(_snapshot(INKLING))

    def rend(messages):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return tok(text, add_special_tokens=False)["input_ids"]

    s = render.build("inkling", rend, lambda t: len(tok(t, add_special_tokens=False)["input_ids"]),
                     render.gsm8k_zero_shot(instruction))
    first = tok.apply_chat_template([{"role": "user", "content": "Hi"}], tokenize=False, add_generation_prompt=True)
    info = render.save("inkling", s, {"template_of_Hi": first, "stop_token": tok.convert_tokens_to_ids(
        "<|content_model_end_sampling|>"), "gsm8k_first_ids": s["gsm8k"][0]["ids"]})
    results.commit()
    return info


def _gpus() -> list[str]:
    return [x.strip() for x in subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True,
        text=True).stdout.splitlines() if x.strip()]


def _ready(proc, log_path: str, timeout_s: float) -> float:
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm exited {proc.returncode}: {open(log_path, errors='replace').read()[-3000:]}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    raise TimeoutError("vllm not ready")


def _vllm_session(tag: str, suite_name: str, repo: str, args: list[str], env: dict, plan: list[dict], extra: dict,
                  probe=None) -> dict:
    sys.path.insert(0, BENCH)
    import client
    t0 = time.time()
    out_dir = f"/results/bench/runs/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    suite = json.load(open(f"/results/bench/suite/{suite_name}.json"))
    path = _snapshot(repo)
    log_path = f"{out_dir}/server.log"
    argv = ["vllm", "serve", path, "--served-model-name", repo, "--port", "8000", *args]
    meta = {"tag": tag, "gpus": _gpus(), "argv": argv[2:], "extra": extra, "plan": plan,
            "suite": json.load(open(f"/results/bench/suite/{suite_name}.info.json"))["sha256"], "model_path": path}
    proc = subprocess.Popen(argv, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env={**os.environ, **env})
    try:
        meta["ready_s"] = round(_ready(proc, log_path, 7200))
        print(f"[bench] vllm ready in {meta['ready_s']} s", flush=True)
        if probe:
            try:
                meta["probe"] = probe(suite)
            except Exception as e:  # noqa: BLE001
                meta["probe"] = {"error": f"{type(e).__name__}: {e}"[:500]}
            print(f"[bench] probe {json.dumps(meta['probe'])[:600]}", flush=True)
        meta["session"] = client.session(suite, plan, port=8000, model=repo, out_dir=out_dir, commit=results.commit,
                                         extra=extra)
    except BaseException as e:  # noqa: BLE001
        meta["error"] = f"{type(e).__name__}: {e}"[:3000]
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        meta["minutes"] = round((time.time() - t0) / 60, 2)
        json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=1)
        results.commit()
    return meta


@app.function(image=nightly, gpu="H200", cpu=8, memory=(65536, 196608), timeout=2 * 3600, volumes=VOLS)
def vllm_inkling(tag: str, plan: list[dict], stop: int, ctx: int = 131072) -> dict:
    """vLLM nightly on 1x H200, the serve arguments of the earlier Inkling reference (no speculation)."""
    args = ["--tensor-parallel-size", "1", "--max-model-len", str(ctx), "--max-logprobs", "20",
            "--gpu-memory-utilization", "0.90", "--max-num-seqs", "128", "--disable-uvicorn-access-log",
            "--no-enable-prefix-caching"]
    return _vllm_session(tag, "inkling", INKLING, args, {}, plan,
                         {"stop_token_ids": [stop], "skip_special_tokens": False, "spaces_between_special_tokens": False})


@app.function(image=v033, gpu="H200:4", cpu=32, memory=(262144, 786432), timeout=2 * 3600, volumes=VOLS)
def vllm_dsv41(tag: str, plan: list[dict]) -> dict:
    """InferenceX's vLLM 0.33 TP4 recipe on 4x H200, no speculation (infra/vllm_ref.py mode `oracle`), with a batch
    of up to 128 so the questions run at the same concurrency as ours."""
    args = ["--language-model-only", "--tokenizer-mode", "deepseek_v41", "--tool-call-parser", "deepseek_v41",
            "--enable-auto-tool-choice", "--reasoning-parser", "deepseek_v41", "--engram-config",
            '{"cpu_offload":true}', "--max-model-len", "131072", "--safetensors-load-strategy", "prefetch",
            "--disable-uvicorn-access-log", "--tensor-parallel-size", "4", "--max-num-batched-tokens", "4096",
            "--max-num-seqs", "128", "--max-cudagraph-capture-size", "128"]

    def probe(suite):  # does vLLM's own chat rendering give the ids we send?
        import urllib.request
        import render
        rows = render.gsm8k_lmeval()[:20]
        same = 0
        diffs = []
        for r, s in zip(rows, suite["gsm8k"]):
            req = urllib.request.Request("http://127.0.0.1:8000/tokenize", data=json.dumps(
                {"model": DSV41, "messages": r["messages"], "add_generation_prompt": True}).encode(),
                headers={"Content-Type": "application/json"})
            ids = json.load(urllib.request.urlopen(req, timeout=60))["tokens"]
            if ids == s["ids"]:
                same += 1
            elif len(diffs) < 2:
                diffs.append({"vllm_tail": ids[-12:], "ours_tail": s["ids"][-12:], "vllm_n": len(ids), "ours_n": len(s["ids"])})
        return {"checked": len(rows), "same_ids": same, "diffs": diffs}

    return _vllm_session(tag, "dsv41", DSV41, args, {"VLLM_USE_RUST_FRONTEND": "1"}, plan, {}, probe)


@app.function(image=cpu_image, cpu=4, memory=8192, timeout=3600, volumes={"/results": results})
def grade(model: str, tags: list[str]) -> dict:
    """Grade every result file of these runs (code answers are run in code_check, which has no network)."""
    sys.path.insert(0, BENCH)
    import grading
    results.reload()
    return grading.grade_runs(model, tags, lambda jobs: list(code_check.map(jobs, return_exceptions=True)))


@app.function(image=cpu_image, cpu=1, memory=2048, timeout=600, block_network=True, max_containers=8)
def code_check(batch: list[dict]) -> list[dict]:
    """Run HumanEval programs written by the model: no network, no volumes, a time limit for each."""
    out = []
    for job in batch:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", job["program"]], capture_output=True, text=True, timeout=20,
                               cwd="/tmp")
            out.append({"id": job["id"], "ok": p.returncode == 0, "err": p.stderr[-200:]})
        except subprocess.TimeoutExpired:
            out.append({"id": job["id"], "ok": False, "err": "timeout"})
    return out


def _metrics(port: int = 8000) -> dict[str, float]:
    """The server's Prometheus counters, summed over label sets except a position label (kept as name[position])."""
    import re
    import urllib.request
    text = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30).read().decode()
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:spec_decode"):
            continue
        m = re.match(r'([a-zA-Z_:]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$', line)
        if not m:
            continue
        name, labels, value = m.group(1), m.group(2) or "", float(m.group(3))
        pos = re.search(r'position="(\d+)"', labels)
        key = f"{name}[{pos.group(1)}]" if pos else name
        out[key] = out.get(key, 0.0) + value
    return out


@app.function(image=nightly, gpu="H200", cpu=8, memory=(65536, 196608), timeout=2 * 3600, volumes=VOLS)
def vllm_accept(tag: str, prompts: str, target: str, serve_args: list[str], temperatures: list[float], n: int = 32,
                max_tokens: int = 256) -> dict:
    """vLLM nightly with the fixed benchmark reference's own serve arguments, on the same token-id prompts as Resin's
    acceptance check (infra/bench/inkling_accept_worker.py): all `n` at once at each temperature, `max_tokens` reply
    tokens with EOS ignored; acceptance length = 1 + accepted / drafts from the server's counters, and per position."""
    import concurrent.futures
    import urllib.request
    t0 = time.time()
    out_dir = f"/results/bench/runs/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    results.reload()
    rows = json.load(open(prompts))["targets"][target][:n]
    path = _snapshot(INKLING)
    log_path = f"{out_dir}/server.log"
    argv = ["vllm", "serve", path, "--served-model-name", INKLING, "--port", "8000", *serve_args]
    res = {"tag": tag, "gpus": _gpus(), "argv": argv[2:], "prompts": prompts, "target": target, "n": len(rows),
           "prompt_tokens": [len(r["ids"]) for r in rows], "max_tokens": max_tokens, "temperatures": {}}
    proc = subprocess.Popen(argv, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=dict(os.environ))

    def one(ids, temp):
        body = json.dumps({"model": INKLING, "prompt": ids, "max_tokens": max_tokens, "temperature": temp,
                           "ignore_eos": True}).encode()
        req = urllib.request.Request("http://127.0.0.1:8000/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            got = json.loads(r.read())
        return got["usage"]["completion_tokens"]

    try:
        res["ready_s"] = round(_ready(proc, log_path, 7200))
        for temp in temperatures:
            before = _metrics()
            t = time.time()
            with concurrent.futures.ThreadPoolExecutor(len(rows)) as ex:
                tokens = list(ex.map(lambda r: one(r["ids"], float(temp)), rows))
            after = _metrics()
            d = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after}
            drafts = d.get("vllm:spec_decode_num_drafts_total", 0.0)
            acc = d.get("vllm:spec_decode_num_accepted_tokens_total", 0.0)
            per = sorted((int(k.split("[")[1][:-1]), v) for k, v in d.items()
                         if k.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total["))
            res["temperatures"][str(temp)] = {
                "drafts": drafts, "draft_tokens": d.get("vllm:spec_decode_num_draft_tokens_total"), "accepted": acc,
                "acceptance_length": round(1 + acc / drafts, 4) if drafts else None,
                "accepted_per_position": [round(v / drafts, 4) for _, v in per] if drafts else None,
                "tokens": sum(tokens), "seconds": round(time.time() - t, 1)}
            print(f"[accept-vllm] T={temp}: {json.dumps(res['temperatures'][str(temp)])}", flush=True)
    except BaseException as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:3000]
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        res["minutes"] = round((time.time() - t0) / 60, 2)
        json.dump(res, open(f"{out_dir}/accept.json", "w"), indent=1)
        results.commit()
    return res
