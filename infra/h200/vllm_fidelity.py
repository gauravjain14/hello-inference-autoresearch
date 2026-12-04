"""Fidelity gate, reference side: vLLM's own top-k prompt logprobs on the teacher-forced oracle sequences, twice.

Modal app `arc-vllm-fidelity`: the same image and TP4 serve arguments as infra/vllm_ref.py's oracle mode (vLLM v0.33.0,
InferenceX recipe, no speculation, chunked prefill 4096), plus `--max-logprobs K` and no prefix caching. Each oracle
row is scored as prompt_ids + vLLM's own greedy continuation (re-encoded, accepted only when its per-token strings
match), one request at a time, `prompt_logprobs=K`. The whole pass runs twice in the same server (runs A and B): the
A/B difference is vLLM's own noise floor under identical chunking and batch 1.

  python -m infra.h200.vllm_fidelity --k 64            (leases 4 GPUs)
Writes arc-results:/lane_a/fidelity/vllm/<tag>/{run_a,run_b}/row<i>.npz with
  ids [n, K] int32, lps [n, K] float32 (rank order), actual [n] float32, tokens [n] int32.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import modal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VLLM_IMAGE = ("vllm/vllm-openai:v0.33.0@sha256:"
              "d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e")
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
N_GPU = 4

app = modal.App("arc-vllm-fidelity")
hf = modal.Volume.from_name("arc-hf-cache", version=2)
results = modal.Volume.from_name("arc-results", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(
        VLLM_IMAGE,
        setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version"],
    )
    .entrypoint([])
    .env({"HF_HOME": "/cache/hf", "HF_HUB_OFFLINE": "1", "VLLM_USE_RUST_FRONTEND": "1",
          "VLLM_ENGINE_READY_TIMEOUT_S": "7200", "PYTHONUNBUFFERED": "1"})
)


def _serve_args(path: str, k: int, extra: list[str]) -> list[str]:
    return ["vllm", "serve", path, "--served-model-name", MODEL, "--port", "8000",
            "--language-model-only", "--tokenizer-mode", "deepseek_v41",
            "--engram-config", '{"cpu_offload":true}', "--max-model-len", "1048576",
            "--safetensors-load-strategy", "prefetch", "--disable-uvicorn-access-log",
            "--tensor-parallel-size", str(N_GPU), "--max-num-batched-tokens", "4096",
            "--max-num-seqs", "16", "--max-cudagraph-capture-size", "64",
            "--max-logprobs", str(k), "--no-enable-prefix-caching", *extra]


def _wait_ready(proc, timeout_s=7200) -> float:
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen("http://localhost:8000/health", timeout=5) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(10)
    raise TimeoutError("server not ready")


def forced_sequences(rows, tok) -> list[dict]:
    out = []
    for i, row in enumerate(rows):
        tokens = (row.get("logprobs") or {}).get("tokens") or []
        ids = tok.encode(row["text"], add_special_tokens=False).ids
        decoded = [tok.decode([t], skip_special_tokens=False) for t in ids]
        gen = ids if len(ids) == len(tokens) and decoded == tokens else []
        out.append({"index": i, "id": row["id"], "prompt": row["prompt_ids"], "gen": gen,
                    "ids": list(row["prompt_ids"]) + list(gen)})
    return out


def _generate(prompt: list[int], k: int, steps: int):
    """vLLM's own decode path: greedy generation (bounded SWA replay as served) with top-k logprobs per token."""
    import httpx
    import numpy as np
    body = {"model": MODEL, "prompt": prompt, "max_tokens": steps, "temperature": 0.0, "logprobs": k,
            "ignore_eos": True, "return_tokens_as_token_ids": True}
    with httpx.Client(timeout=7200) as c:
        r = c.post("http://localhost:8000/v1/completions", json=body).json()
    lp = r["choices"][0]["logprobs"]
    tid = lambda s: int(s.split(":", 1)[1])  # noqa: E731 - "token_id:123"
    ids = np.asarray([tid(t) for t in lp["tokens"]], dtype=np.int32)
    top_ids = np.full((len(ids), k), -1, dtype=np.int32)
    top_lps = np.full((len(ids), k), -np.inf, dtype=np.float32)
    for t, entry in enumerate(lp["top_logprobs"]):
        ranked = sorted(((v, tid(key)) for key, v in (entry or {}).items()), reverse=True)[:k]
        for j, (v, i) in enumerate(ranked):
            top_ids[t, j], top_lps[t, j] = i, v
    return ids, top_ids, top_lps


def _greedy(prompt: list[int], steps: int) -> list[int]:
    """vLLM's own greedy continuation (stops at EOS, like the oracle's), as token ids."""
    import httpx
    body = {"model": MODEL, "prompt": prompt, "max_tokens": steps, "temperature": 0.0, "logprobs": 1,
            "return_tokens_as_token_ids": True}
    with httpx.Client(timeout=7200) as c:
        r = c.post("http://localhost:8000/v1/completions", json=body).json()
    return [int(t.split(":", 1)[1]) for t in r["choices"][0]["logprobs"]["tokens"]]


def prompt_sequences(prompts: list[dict], path: str) -> list[dict]:
    """A prompt file (bench/fidelity_prompts_v2.jsonl schema: messages, template_kwargs, max_tokens): the model's chat
    template gives the prompt ids; vLLM's greedy continuation (with the server up) gives the teacher-forced tail."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    out = []
    for i, p in enumerate(prompts):
        if p.get("prompt_ids"):  # explicit token ids (e.g. truncated or shifted variants of another row)
            ids = [int(x) for x in p["prompt_ids"]]
        else:
            text = p.get("text") or tok.apply_chat_template(p["messages"], tokenize=False, add_generation_prompt=True,
                                                            **p.get("template_kwargs", {}))
            ids = tok(text, add_special_tokens=False)["input_ids"]
        gen = _greedy(ids, int(p.get("max_tokens", 256)))
        out.append({"index": i, "id": p["id"], "prompt": ids, "gen": gen, "ids": list(ids) + gen})
    return out


def _score(seq: list[int], k: int):
    import httpx
    import numpy as np
    body = {"model": MODEL, "prompt": seq, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": k}
    with httpx.Client(timeout=7200) as c:
        r = c.post("http://localhost:8000/v1/completions", json=body).json()
    plp = r["choices"][0]["prompt_logprobs"]
    n = len(seq)
    ids = np.full((n, k), -1, dtype=np.int32)
    lps = np.full((n, k), -np.inf, dtype=np.float32)
    actual = np.full(n, np.nan, dtype=np.float32)
    for t in range(1, n):
        entry = plp[t]
        if not entry:
            continue
        ranked = sorted(((v["rank"], int(key), v["logprob"]) for key, v in entry.items() if v.get("rank")),
                        key=lambda x: x[0])
        for j, (rank, tid, lp) in enumerate(ranked[:k]):
            ids[t, j], lps[t, j] = tid, lp
        hit = entry.get(str(seq[t]))
        if hit is not None:
            actual[t] = hit["logprob"]
    return ids, lps, actual


@app.function(image=image, gpu=f"H200:{N_GPU}", cpu=32, memory=(262144, 786432), timeout=6 * 3600,
              volumes={"/cache": hf, "/results": results})
def run(tag: str, k: int, oracle_rel: str, passes: int = 2, extra: list[str] | None = None,
        env_extra: dict | None = None, gen_tokens: int = 128) -> dict:
    import numpy as np
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer
    path = snapshot_download(MODEL, local_files_only=True)
    out_dir = f"/results/lane_a/fidelity/vllm/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    gpus = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.split("\n")
    meta = {"tag": tag, "k": k, "image": VLLM_IMAGE, "gpus": [g for g in gpus if g], "extra": extra or [],
            "env_extra": env_extra or {}, "gen_tokens": gen_tokens}
    # An oracle JSON (rows with prompt_ids and vLLM's greedy text) or a prompt file (.jsonl: messages; the
    # continuation is generated below, with the server up).
    prompt_file = oracle_rel.endswith(".jsonl")
    seqs = []
    if not prompt_file:
        rows = json.load(open(f"/results/{oracle_rel}"))
        seqs = forced_sequences(rows, Tokenizer.from_file(f"{path}/tokenizer.json"))
    meta["source"] = oracle_rel
    log = open(f"{out_dir}/server.log", "w")
    proc = subprocess.Popen(_serve_args(path, k, extra or []), stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, **(env_extra or {})})
    try:
        meta["ready_s"] = round(_wait_ready(proc))
        if prompt_file:
            prompts = [json.loads(x) for x in open(f"/results/{oracle_rel}") if x.strip()]
            seqs = prompt_sequences(prompts, path)
        json.dump([{k2: v for k2, v in s.items() if k2 != "ids"} | {"n": len(s["ids"])} for s in seqs],
                  open(f"{out_dir}/sequences.json", "w"))
        meta["passes"] = []
        for p in range(passes):
            name = f"run_{'abcdefgh'[p]}"
            os.makedirs(f"{out_dir}/{name}", exist_ok=True)
            t0 = time.time()
            for s in seqs:
                ids, lps, actual = _score(s["ids"], k)
                np.savez_compressed(f"{out_dir}/{name}/row{s['index']}.npz", ids=ids, lps=lps, actual=actual,
                                    tokens=np.asarray(s["ids"], dtype=np.int32), n_prompt=len(s["prompt"]))
            meta["passes"].append({"name": name, "seconds": round(time.time() - t0, 1)})
            results.commit()
        for p in range(passes if gen_tokens else 0):  # decode path, twice (its own A/B floor)
            name = f"gen_{'abcdefgh'[p]}"
            os.makedirs(f"{out_dir}/{name}", exist_ok=True)
            t0 = time.time()
            for s in seqs:
                ids, top_ids, top_lps = _generate(list(s["prompt"]), k, gen_tokens)
                np.savez_compressed(f"{out_dir}/{name}/row{s['index']}.npz", ids=ids, top_ids=top_ids,
                                    top_lps=top_lps, n_prompt=len(s["prompt"]))
            meta["passes"].append({"name": name, "seconds": round(time.time() - t0, 1)})
            results.commit()
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        json.dump(meta, open(f"{out_dir}/meta.json", "w"), indent=1)
        results.commit()
    return meta


@app.function(image=image, cpu=2, memory=8192, timeout=900)
def source_grep(patterns: list[str], context: int = 0, glob: str = "*.py") -> dict:
    """Read-only look at the reference engine's own source (which SWA-replay / quantization semantics it runs)."""
    import vllm
    root = os.path.dirname(vllm.__file__)
    out = {"root": root, "version": getattr(vllm, "__version__", None), "hits": {}}
    for pat in patterns:
        r = subprocess.run(["grep", "-rn", "-i", f"-C{context}", "--include", glob, "-E", pat, root],
                           capture_output=True, text=True)
        out["hits"][pat] = r.stdout[-60000:]
    return out


@app.function(image=image, cpu=2, memory=8192, timeout=900)
def source_read(rel_paths: list[str], list_dirs: list[str] | None = None) -> dict:
    import vllm
    root = os.path.dirname(vllm.__file__)
    out = {rel: open(os.path.join(root, rel)).read() for rel in rel_paths if os.path.exists(os.path.join(root, rel))}
    for d in list_dirs or []:
        out[f"LIST:{d}"] = sorted(os.path.relpath(os.path.join(a, f), root) for a, _, fs in os.walk(os.path.join(root, d))
                                  for f in fs if f.endswith(".py"))
    return out


def main():
    sys.path.insert(0, ROOT)
    from arc import ledger
    from infra.h200.lease import lease_whole

    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--oracle", default="vllm_ref/20261201-200057-oracle-c1/oracle.json")
    ap.add_argument("--batch-invariant", action="store_true", help="set VLLM_BATCH_INVARIANT=1")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    tag = a.tag or (time.strftime("%Y%m%d-%H%M%S") + f"-k{a.k}" + ("-bi" if a.batch_invariant else ""))
    env_extra = {"VLLM_BATCH_INVARIANT": "1"} if a.batch_invariant else {}
    with lease_whole(N_GPU, f"lane_a-vllm-fidelity-{tag}"):
        with modal.enable_output(), app.run(detach=False) as running:
            meta = run.remote(tag, a.k, a.oracle, a.passes, [], env_extra)
            app_id = running.app_id
    ledger.append("dsv41-h200", "lane_a", {"kind": "fidelity_vllm_reference", "tag": tag, "app_id": app_id,
                                           **{k2: v for k2, v in meta.items() if k2 != "extra"}})
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
