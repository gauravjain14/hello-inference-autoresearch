"""CPU-only: dump the arc-hf-cache DeepSeek-V4.1-Flash checkpoint's configs and every tensor header (name, dtype,
shape) so the Resin loader can be checked against it without a GPU.

  modal run infra/h200/inspect_ckpt.py
Writes arc-results:/lane_a/ckpt_inspect/{config.json,inference_config.json,tensors.json} and prints a summary.
"""
import json
import os
import struct

import modal

app = modal.App("arc-inspect-ckpt")
hf = modal.Volume.from_name("arc-hf-cache", version=2)
results = modal.Volume.from_name("arc-results", create_if_missing=True, version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==0.36.0")
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


@app.function(image=image, volumes={"/cache": hf, "/results": results}, timeout=1800, cpu=4, memory=8192)
def inspect() -> dict:
    os.environ["HF_HOME"] = "/cache/hf"
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL, local_files_only=True)
    out = "/results/lane_a/ckpt_inspect"
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(f"{path}/config.json"))
    inf = json.load(open(f"{path}/inference/config.json"))
    idx = json.load(open(f"{path}/model.safetensors.index.json"))
    tensors = {}
    files = sorted(set(idx["weight_map"].values()))
    missing_files = []
    for f in files:
        p = f"{path}/{f}"
        if not os.path.exists(p):
            missing_files.append(f)
            continue
        with open(p, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            tensors[k] = {"dtype": v["dtype"], "shape": v["shape"], "file": f}
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=1)
    json.dump(inf, open(f"{out}/inference_config.json", "w"), indent=1)
    json.dump(tensors, open(f"{out}/tensors.json", "w"))
    listing = sorted(os.listdir(path))
    inf_listing = sorted(os.listdir(f"{path}/inference"))
    results.commit()
    return {"path": path, "n_files": len(files), "missing_files": missing_files, "n_tensors": len(tensors),
            "n_index": len(idx["weight_map"]), "listing": listing, "inference_listing": inf_listing,
            "config": cfg, "inference_config": inf,
            "total_bytes": idx.get("metadata", {}).get("total_size")}


@app.local_entrypoint()
def main():
    r = inspect.remote()
    os.makedirs("runs/dsv41-h200/artifacts/lane_a", exist_ok=True)
    json.dump(r, open("runs/dsv41-h200/artifacts/lane_a/ckpt_inspect.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k not in ("config", "inference_config")}, indent=1))
