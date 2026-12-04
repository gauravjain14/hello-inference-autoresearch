"""Job `fetch` (CPU only): the model's weights into the `arc-hf-cache` volume, plus the GSM8K test split for the
accuracy eval. Checks the cache first; downloads only what is missing. Anonymous unless the run names a Modal secret
holding HF_TOKEN (spec weights.hf_token_secret, env ARC_HF_SECRET): then these functions, and no other job, mount it.

A checkpoint folder (weights.path) becomes a snapshot of the run's model in the Hugging Face cache layout, at a
revision that is the content hash of its files (manifest_sha), so every later job finds it as it finds a download.

App name, timeout: env ARC_JOB_APP / ARC_JOB_TIMEOUT (set by infra.launcher.job before import).
"""
from __future__ import annotations

import json
import os
import time

import modal

app = modal.App(os.environ.get("ARC_JOB_APP", "arc-run-dev-fetch"))
vol = modal.Volume.from_name("arc-hf-cache", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_transfer]==0.36.0", "pyarrow==21.0.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/cache/hf"})
)
TIMEOUT = int(os.environ.get("ARC_JOB_TIMEOUT", "7200"))
GSM8K = "/cache/arc/gsm8k_test.jsonl"
SECRET = os.environ.get("ARC_HF_SECRET")  # a Modal secret's name (never the token)
SECRETS = [modal.Secret.from_name(SECRET, required_keys=["HF_TOKEN"])] if SECRET else []


def manifest_sha(root: str) -> str:
    """The content hash of a checkpoint folder (every file's relative path and bytes), 40 hex digits: the shape of a
    commit hash, which the Hugging Face cache resolves as a snapshot without a ref."""
    import hashlib
    h = hashlib.sha256()
    for dirpath, dirs, names in sorted(os.walk(root)):
        dirs.sort()
        for n in sorted(names):
            p = os.path.join(dirpath, n)
            h.update(os.path.relpath(p, root).encode() + b"\0")
            with open(p, "rb") as f:
                for block in iter(lambda: f.read(1 << 24), b""):
                    h.update(block)
            h.update(b"\0")
    return h.hexdigest()[:40]


def snapshot_dir(cache: str, repo: str, revision: str) -> str:
    """Where the Hugging Face cache (HF_HOME=<cache>/hf) keeps `repo` at `revision`."""
    return os.path.join(cache, "hf", "hub", "models--" + repo.replace("/", "--"), "snapshots", revision)


def _complete(path: str, required: list[str] | None = None) -> bool:
    if not all(os.path.exists(os.path.join(path, f)) for f in required or []):
        return False
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        shards = set(json.load(open(idx))["weight_map"].values())
        return all(os.path.exists(os.path.join(path, s)) for s in shards)
    return any(f.endswith(".safetensors") for f in os.listdir(path)) and os.path.exists(
        os.path.join(path, "config.json"))


@app.function(image=image, volumes={"/cache": vol}, timeout=TIMEOUT, cpu=8, memory=16384, secrets=SECRETS)
def fetch(repo: str, revision: str | None, allow: list[str], ignore: list[str],
          required: list[str] | None = None) -> dict:
    """Snapshot `repo` into the HF cache volume; `required`: files the runner needs (a cached snapshot without them is
    completed)."""
    from huggingface_hub import snapshot_download

    t0 = time.time()
    cached = False
    try:
        path = snapshot_download(repo, revision=revision, local_files_only=True, allow_patterns=allow,
                                 ignore_patterns=ignore)
        cached = _complete(path, required)
    except Exception:  # noqa: BLE001 - not in the cache yet
        path = None
    if not cached:
        path = snapshot_download(repo, revision=revision, allow_patterns=allow, ignore_patterns=ignore, max_workers=16)
        vol.commit()
    return _describe(repo, path, cached, t0)


def _gsm8k() -> dict:
    """The GSM8K test split for the accuracy eval, into the volume once."""
    from huggingface_hub import hf_hub_download

    gsm = {"cached": os.path.exists(GSM8K)}
    if not gsm["cached"]:
        import pyarrow.parquet as pq

        pq_path = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset", token=False)
        rows = pq.read_table(pq_path).to_pylist()
        os.makedirs(os.path.dirname(GSM8K), exist_ok=True)
        with open(GSM8K, "w") as f:
            for r in rows:
                f.write(json.dumps({"question": r["question"], "answer": r["answer"]}) + "\n")
        vol.commit()
        gsm["rows"] = len(rows)
    return gsm


def _describe(repo: str, path: str, cached: bool, t0: float) -> dict:
    """The weights phase's result for a snapshot folder (files, size, revision, the config's context and type)."""
    files = {}
    for root, _, names in os.walk(path):
        for f in names:
            p = os.path.join(root, f)
            files[os.path.relpath(p, path)] = os.path.getsize(p)
    rev = os.path.basename(os.path.normpath(path))
    gsm = _gsm8k()
    cfg = {}
    try:
        cfg = json.load(open(os.path.join(path, "config.json")))
    except OSError:
        pass
    return {"repo": repo, "revision": rev, "path": path, "gb": round(sum(files.values()) / 1e9, 2),
            "files": len(files), "cached": cached, "minutes": round((time.time() - t0) / 60, 2), "gsm8k": gsm,
            "max_position_embeddings": cfg.get("max_position_embeddings"),
            "model_type": cfg.get("model_type")}


@app.function(image=image, volumes={"/cache": vol}, timeout=TIMEOUT, cpu=8, memory=16384)
def adopt(repo: str, src: str, expect: str | None = None) -> dict:
    """A checkpoint folder on the volume (`src`, relative to it) as a snapshot of `repo` at its content hash: linked
    file by file with relative links (each job mounts the volume elsewhere), built aside and renamed into place.
    `expect`: the hash of the folder it was uploaded from; a different hash is an incomplete or changed upload."""
    t0 = time.time()
    root = os.path.join("/cache", src.strip("/"))
    if not os.path.isfile(os.path.join(root, "config.json")):
        raise FileNotFoundError(f"{src}: no config.json in that folder of the arc-hf-cache volume")
    sha = manifest_sha(root)
    if expect and sha != expect:
        raise ValueError(f"the checkpoint on the volume hashes to {sha}, not {expect}: the upload is incomplete or "
                         f"changed")
    snap = snapshot_dir("/cache", repo, sha)
    cached = os.path.isdir(snap)
    if not cached:
        part = f"{snap}.partial"
        if os.path.exists(part):  # an earlier attempt that stopped half way: set aside, never deleted
            os.rename(part, f"{part}.{int(time.time())}")
        for dirpath, _, names in os.walk(root):
            for n in names:
                p = os.path.join(dirpath, n)
                dst = os.path.join(part, os.path.relpath(p, root))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.symlink(os.path.relpath(p, os.path.dirname(os.path.join(snap, os.path.relpath(p, root)))), dst)
        os.rename(part, snap)
        vol.commit()
    return {**_describe(repo, snap, cached, t0), "source": src}


@app.function(image=image, volumes={"/cache": vol}, timeout=900, cpu=2, memory=4096, secrets=SECRETS)
def inspect(repo: str, revision: str | None, src: str | None = None) -> dict:
    """config.json and the weight set's size before anything is downloaded, for feasibility: of `repo` on Hugging
    Face (with the run's token when it names one), or of a folder on the volume. The weight set is the top-level
    safetensors when there are any (the rule of arc/feasibility.py)."""
    if src:
        root = os.path.join("/cache", src.strip("/"))
        cfg = json.load(open(os.path.join(root, "config.json")))
        st = [(os.path.relpath(os.path.join(d, n), root), os.path.getsize(os.path.join(d, n)))
              for d, _, names in os.walk(root) for n in names if n.endswith(".safetensors")]
        sha, gated, tag = None, False, None
    else:
        from huggingface_hub import HfApi, hf_hub_download

        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        cfg = json.load(open(hf_hub_download(repo, "config.json", revision=info.sha)))
        st = [(s.rfilename, s.size or 0) for s in info.siblings or [] if s.rfilename.endswith(".safetensors")]
        sha, gated, tag = info.sha, bool(info.gated), getattr(info, "pipeline_tag", None)
    use = [x for x in st if "/" not in x[0]] or st
    return {"config": cfg, "meta": {"sha": sha, "gated_with_access": gated, "gated": False,
                                    "safetensors_files": len(use), "weights_bytes": sum(sz for _, sz in use),
                                    "pipeline_tag": tag}}
