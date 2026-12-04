"""Lane D: download the dev-target model (gpt-oss-20b, Resin's pinned revision) into the `arc-hf-cache` volume.

CPU only, like infra/fetch_weights.py. Only the files Resin's checkpoint loader reads are fetched (top-level
config/tokenizer/safetensors); the repo's duplicate `original/` and `metal/` weight sets are skipped.

    /home/gaurav/anaconda3/bin/modal run infra/io/fetch_dev_model.py
"""
import os
import time

import modal

REPO = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"  # engine/resin/deploy/models.py MODEL_SPECS["gpt-oss-20b"]
PATTERNS = ["*.json", "*.jinja", "*.model", "tokenizer*", "model*.safetensors", "merges.txt", "vocab.json"]
IGNORE = ["original/*", "metal/*"]

app = modal.App("arc-io-fetch")
vol = modal.Volume.from_name("arc-hf-cache", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_transfer]==0.36.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf"})
)


@app.function(image=image, volumes={"/cache": vol}, timeout=2 * 3600, cpu=8, memory=16384)
def fetch() -> dict:
    from huggingface_hub import snapshot_download

    t0 = time.time()
    path = snapshot_download(repo_id=REPO, revision=REVISION, allow_patterns=PATTERNS, ignore_patterns=IGNORE,
                             max_workers=16)
    vol.commit()
    files = {}
    for root, _, names in os.walk(path):
        for f in names:
            p = os.path.join(root, f)
            files[os.path.relpath(p, path)] = os.path.getsize(p)
    return {"repo": REPO, "revision": REVISION, "path": path, "gb": round(sum(files.values()) / 1e9, 2),
            "files": sorted(files), "minutes": round((time.time() - t0) / 60, 1)}


@app.local_entrypoint()
def main():
    print(fetch.remote(), flush=True)
