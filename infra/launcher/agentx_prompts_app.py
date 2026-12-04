"""Modal app arc-agentx-prompts (CPU): runs infra/launcher/agentx_prompts.py with the installed harness in the engine
image, the model's tokenizer from the HF cache volume, offline.

    python -m infra.launcher.agentx_prompts_app <repo> [context] [mode]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

from infra.launcher import resin_app as R

app = modal.App("arc-agentx-prompts")
DATASET = "semianalysis_cc_traces_weka_062126"  # loadgen.DATASET, the fixed benchmark's trace


CACHE = "prompts/agentx/cache"  # on the results volume: <key>.json, one per (model, revision, context, targets, harness, builder)


def cache_key(repo: str, revision: str | None, context: int | None, targets: list[dict]) -> str:
    """What a prompt file depends on: the model and revision (its tokenizer and chat template), the context, the
    requests asked for, the trace, the harness as pinned in the image (agentx_requirements.txt) and the builder's code."""
    import hashlib

    here = Path(__file__).parent
    parts = {"repo": repo, "revision": revision, "context": context, "dataset": DATASET,
             "targets": sorted(({"tokens": int(x["tokens"]), "n": int(x["n"])} for x in targets),
                               key=lambda x: (x["tokens"], x["n"])),
             "harness": hashlib.sha256((here / "agentx_requirements.txt").read_bytes()).hexdigest(),
             "builder": hashlib.sha256((here / "agentx_prompts.py").read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


@app.function(image=R.image, cpu=8, memory=(32768, 65536), timeout=3600, volumes=R.VOLUMES, env=R.CONTAINER_ENV)
def build(script: str, repo: str, revision: str | None, context: int | None, mode: str, targets: list | None = None,
          sample: int = 40, key: str | None = None) -> dict:
    import os
    import subprocess

    from huggingface_hub import snapshot_download

    cached = f"{R.RESULTS}/{CACHE}/{key}.json" if key else None
    if cached:
        R.results_volume.reload()
        if os.path.exists(cached):  # built before for the same inputs: the same file, no harness run
            return {**json.load(open(cached)), "cache": "hit", "key": key}

    ckpt = snapshot_download(repo, revision=revision, local_files_only=True)  # the path the benchmark passes
    open("/tmp/agentx_prompts.py", "w").write(script)
    spec = {"model": repo, "tokenizer": ckpt, "context": context, "dataset": DATASET, "mode": mode, "targets": targets or [],
            "sample": sample}
    json.dump(spec, open("/tmp/spec.json", "w"))
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    p = subprocess.run(["/opt/agentx/bin/python", "/tmp/agentx_prompts.py", "/tmp/spec.json", "/tmp/out.json"],
                       capture_output=True, text=True, env=env, timeout=3500)
    out = json.load(open("/tmp/out.json")) if os.path.exists("/tmp/out.json") else {}
    res = {"rc": p.returncode, "log": (p.stdout + p.stderr)[-6000:], **out}
    if mode == "prompts" and out.get("targets"):
        import hashlib

        raw = open("/tmp/out.json", "rb").read()
        sha = hashlib.sha256(raw).hexdigest()
        path = f"{R.RESULTS}/prompts/agentx/{repo.replace('/', '--')}-{sha[:16]}.json"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "wb").write(raw)
        R.results_volume.commit()
        res.update(file=path, sha256=sha, targets={k: [{x: v for x, v in b.items() if x != "ids"} for b in picks]
                                                   for k, picks in out["targets"].items()}, wire=out.get("wire"))
        if cached and not res["rc"]:
            os.makedirs(os.path.dirname(cached), exist_ok=True)
            json.dump({k: v for k, v in res.items() if k != "log"}, open(cached, "w"))
            R.results_volume.commit()
        res.update(cache="built", key=key)
    return res


def prompt_file(repo: str, revision: str | None, context: int | None, targets: list[dict]) -> dict:
    """The CPU step, once per (model, revision, context, targets, harness, builder): {file (on the results volume),
    sha256, info, targets (without the ids), wire, cache ("hit" or "built"), key}."""
    script = (Path(__file__).parent / "agentx_prompts.py").read_text()
    with modal.enable_output(), app.run():
        return build.remote(script, repo, revision, context, "prompts", targets, key=cache_key(repo, revision, context, targets))


if __name__ == "__main__":
    repo = sys.argv[1]
    context = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    mode = sys.argv[3] if len(sys.argv) > 3 else "structure"
    script = (Path(__file__).parent / "agentx_prompts.py").read_text()
    targets = json.loads(sys.argv[4]) if len(sys.argv) > 4 else None
    with modal.enable_output(), app.run():
        print(json.dumps(build.remote(script, repo, None, context, mode, targets), indent=1, default=str))
