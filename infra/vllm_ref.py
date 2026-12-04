"""Reference engine on 4x H200: InferenceX's own vLLM image and TP4 recipe for DeepSeek-V4.1-Flash.

Modes:
  oracle  Pure target model (no speculative decoding). Records greedy outputs and prompt logprobs on fixed prompts.
          Every arc engine build is gated against these.
  agentx  InferenceX's recipe with DSpark5 and the golden synthetic acceptance length (3.51), run under the official
          AgentX harness at one concurrency point, to calibrate Modal hardware against the published curve.

  python -m infra.vllm_ref --mode oracle
  python -m infra.vllm_ref --mode agentx --conc 16 --duration 1200
Each run holds a GPU lease, so the 5-GPU cap is enforced locally.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time

import modal

VLLM_IMAGE = ("vllm/vllm-openai:v0.33.0@sha256:"
              "d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e")
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
GOLDEN_AL = 3.51  # DSpark5, thinking on (InferenceX golden_al_distribution @ b4e8310)
N_GPU = 4

app = modal.App("arc-vllm-ref")
hf = modal.Volume.from_name("arc-hf-cache", version=2)
results = modal.Volume.from_name("arc-results", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(
        VLLM_IMAGE,
        setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version"],
    )
    .entrypoint([])
    .run_commands("python3 -m venv /opt/agentx && /opt/agentx/bin/pip install -q 'agentx-harness==1.0.14'")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_OFFLINE": "1", "VLLM_USE_RUST_FRONTEND": "1",
          "VLLM_ENGINE_READY_TIMEOUT_S": "7200", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(os.path.join(os.path.dirname(__file__), "..", "bench"), "/root/bench")
)


DATASETS = ("semianalysisai/cc-traces-weka-062126", "semianalysisai/cc-traces-weka-062126-256k")
_DS_CHECK = ("import sys; from datasets import load_dataset; "
             "[print(n, len(load_dataset(n, split='train'))) for n in sys.argv[1:]]")


@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes={"/cache": hf})
def warm_datasets() -> str:
    """Materialize the AgentX trace corpora in the `datasets` cache on the volume (online once, offline after)."""
    env = {**os.environ, "HF_HUB_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0"}
    p = subprocess.run(["/opt/agentx/bin/python", "-c", _DS_CHECK, *DATASETS], env=env, capture_output=True, text=True)
    hf.commit()
    return p.stdout + p.stderr[-2000:]


def _datasets_ok() -> None:
    """Fail fast, before any model load, if the harness can't see its corpus offline."""
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    p = subprocess.run(["/opt/agentx/bin/python", "-c", _DS_CHECK, DATASETS[0]], env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("AgentX corpus not loadable offline; run warm_datasets first:\n" + p.stderr[-1500:])


def _model_path() -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL, local_files_only=True)


def _serve_args(path: str, mode: str, conc: int) -> list[str]:
    # InferenceX h200-fp4-mtp/agentic.yaml base + override_tp4_c<conc>
    seqs = min(256, max(16, 2 * conc))
    graph = 64
    while graph < min(512, conc * 6):
        graph *= 2
    args = [
        "vllm", "serve", path, "--served-model-name", MODEL, "--port", "8000",
        "--language-model-only", "--tokenizer-mode", "deepseek_v41", "--tool-call-parser", "deepseek_v41",
        "--enable-auto-tool-choice", "--reasoning-parser", "deepseek_v41",
        "--engram-config", '{"cpu_offload":true}', "--max-model-len", "1048576",
        "--safetensors-load-strategy", "prefetch", "--disable-uvicorn-access-log",
        "--tensor-parallel-size", str(N_GPU), "--max-num-batched-tokens", "4096",
        "--max-num-seqs", str(seqs), "--max-cudagraph-capture-size", str(graph),
    ]
    if mode == "agentx":
        args += ["--speculative-config", json.dumps({
            "method": "dspark", "num_speculative_tokens": 5, "draft_sample_method": "probabilistic",
            "rejection_sample_method": "synthetic", "synthetic_acceptance_length": GOLDEN_AL,
            "enable_adaptive_verification": False})]
    return args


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


def _gpu_names() -> list[str]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    return [x.strip() for x in out.splitlines() if x.strip()]


def _oracle(out_dir: str, path: str) -> dict:
    import httpx
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    prompts = [json.loads(x) for x in open("/root/bench/oracle_prompts.jsonl")]
    rows = []
    with httpx.Client(timeout=3600) as c:
        for p in prompts:
            text = p.get("text") or tok.apply_chat_template(p["messages"], tokenize=False,
                                                            add_generation_prompt=True,
                                                            **p.get("template_kwargs", {}))
            ids = tok(text, add_special_tokens=False)["input_ids"]
            body = {"model": MODEL, "prompt": ids, "max_tokens": p.get("max_tokens", 256), "temperature": 0.0,
                    "logprobs": 5, "prompt_logprobs": 1 if len(ids) <= 140_000 else None}
            t = time.time()
            r = c.post("http://localhost:8000/v1/completions", json=body).json()
            ch = r["choices"][0]
            rows.append({"id": p["id"], "n_prompt": len(ids), "prompt_ids": ids, "text": ch["text"],
                         "logprobs": ch.get("logprobs"), "prompt_logprobs": ch.get("prompt_logprobs"),
                         "usage": r.get("usage"), "s": round(time.time() - t, 2)})
    with open(f"{out_dir}/oracle.json", "w") as f:
        json.dump(rows, f)
    return {"prompts": len(rows), "file": f"{out_dir}/oracle.json"}


def _agentx(out_dir: str, path: str, conc: int, duration: int) -> dict:
    argv = ["/opt/agentx/bin/agentx", "profile", "--url", "http://localhost:8000", "--model", MODEL,
            "--tokenizer", path, "--concurrency", str(conc), "--benchmark-duration", str(duration),
            "--tokenizer-trust-remote-code", "--server-metrics", "http://localhost:8000/metrics",
            "--output-artifact-dir", f"{out_dir}/aiperf_artifacts",
            "--public-dataset", "semianalysis_cc_traces_weka_062126"]
    if duration <= 1200:
        argv += ["--warmup-requests-per-lane", "1"]  # InferenceX AIPERF_EXPERIMENTAL_FAST settings
    env = {**os.environ, "AIPERF_REQUIRED_SERVER_METRIC_PREFIX": "vllm:", "HF_DATASETS_OFFLINE": "1"}
    t = time.time()
    p = subprocess.run(argv, env=env, capture_output=True, text=True)
    open(f"{out_dir}/agentx.stdout", "w").write(p.stdout)
    open(f"{out_dir}/agentx.stderr", "w").write(p.stderr)
    return {"rc": p.returncode, "minutes": round((time.time() - t) / 60, 1), "argv": argv}


@app.function(image=image, gpu=f"H200:{N_GPU}", cpu=32, memory=(262144, 786432), timeout=4 * 3600,
              volumes={"/cache": hf, "/results": results})
def run(mode: str, conc: int, duration: int, tag: str) -> dict:
    if mode == "agentx":
        _datasets_ok()
    path = _model_path()
    out_dir = f"/results/vllm_ref/{tag}"
    os.makedirs(out_dir, exist_ok=True)
    meta = {"mode": mode, "conc": conc, "duration": duration, "gpus": _gpu_names(), "image": VLLM_IMAGE,
            "model_path": path}
    log = open(f"{out_dir}/server.log", "w")
    proc = subprocess.Popen(_serve_args(path, mode, conc), stdout=log, stderr=subprocess.STDOUT)
    try:
        meta["ready_s"] = round(_wait_ready(proc))
        meta["result"] = _oracle(out_dir, path) if mode == "oracle" else _agentx(out_dir, path, conc, duration)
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


def main():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from arc import ledger
    from arc.gpu_lease import gpu_lease

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["oracle", "agentx", "warm"], required=True)
    ap.add_argument("--conc", type=int, default=1)
    ap.add_argument("--duration", type=int, default=1200)
    a = ap.parse_args()
    if a.mode == "warm":
        with modal.enable_output(), app.run(detach=False):
            print(warm_datasets.remote())
        return
    tag = time.strftime("%Y%m%d-%H%M%S") + f"-{a.mode}-c{a.conc}"
    with gpu_lease(N_GPU, f"vllm-ref-{tag}"):
        ledger.append("dsv41-h200", "runs", {"kind": "vllm_ref_start", "tag": tag, **vars(a)})
        with modal.enable_output(), app.run(detach=False):
            meta = run.remote(a.mode, a.conc, a.duration, tag)
        ledger.append("dsv41-h200", "runs", {"kind": "vllm_ref_done", "tag": tag, "meta": meta})
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
