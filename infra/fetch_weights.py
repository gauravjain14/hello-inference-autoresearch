"""Download model weights and the AgentX trace corpora into the `arc-hf-cache` Modal Volume.

Run detached:  modal run --detach infra/fetch_weights.py
CPU only, so it's cheap. Each repo downloads in its own container, in parallel.
"""
import os
import time

import modal

app = modal.App("arc-fetch-weights")
vol = modal.Volume.from_name("arc-hf-cache", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_transfer]==0.36.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf"})
)

REPOS = [
    ("deepseek-ai/DeepSeek-V4.1-Flash", "model"),
    ("thinkingmachines/Inkling-2-Mini", "model"),
    ("allenai/olmicro-2.7b-base", "model"),
    ("semianalysisai/cc-traces-weka-062126", "dataset"),
    ("semianalysisai/cc-traces-weka-062126-256k", "dataset"),
]


@app.function(image=image, volumes={"/cache": vol}, timeout=6 * 3600, cpu=8, memory=16384)
def fetch(repo_id: str, repo_type: str) -> dict:
    from huggingface_hub import snapshot_download

    t0 = time.time()
    path = snapshot_download(repo_id=repo_id, repo_type=repo_type, max_workers=16)
    vol.commit()
    size = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                size += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return {"repo": repo_id, "path": path, "gb": round(size / 1e9, 1), "minutes": round((time.time() - t0) / 60, 1)}


@app.local_entrypoint()
def main():
    for res in fetch.starmap(REPOS, return_exceptions=True):
        print(res, flush=True)
