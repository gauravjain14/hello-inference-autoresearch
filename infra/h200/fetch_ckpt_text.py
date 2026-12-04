"""CPU-only: copy the checkpoint's small reference files (inference/*.py, README, chat template, tokenizer config) to
arc-results:/lane_a/ckpt_text/ so they can be read locally. Weights are never copied.

  modal run infra/h200/fetch_ckpt_text.py
"""
import os
import shutil

import modal

app = modal.App("arc-fetch-ckpt-text")
hf = modal.Volume.from_name("arc-hf-cache", version=2)
results = modal.Volume.from_name("arc-results", create_if_missing=True, version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.0")


@app.function(image=image, volumes={"/cache": hf, "/results": results}, timeout=600, cpu=2)
def fetch() -> list:
    os.environ["HF_HOME"] = "/cache/hf"
    from huggingface_hub import snapshot_download
    path = snapshot_download("deepseek-ai/DeepSeek-V4.1-Flash", local_files_only=True)
    out = "/results/lane_a/ckpt_text"
    os.makedirs(out, exist_ok=True)
    copied = []
    for rel in ["README.md", "chat_template.jinja", "tokenizer_config.json", "generation_config.json",
                *[f"inference/{f}" for f in os.listdir(f"{path}/inference") if not os.path.isdir(f"{path}/inference/{f}")],
                *[f"encoding/{f}" for f in (os.listdir(f"{path}/encoding") if os.path.isdir(f"{path}/encoding") else [])]]:
        src = f"{path}/{rel}"
        if os.path.isfile(src) and os.path.getsize(src) < 5_000_000:
            dst = f"{out}/{rel}"
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            copied.append(rel)
    results.commit()
    return copied


@app.local_entrypoint()
def main():
    print(fetch.remote())
