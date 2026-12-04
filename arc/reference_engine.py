"""Which reference engine serves this model: resolved by the run itself, before it takes a GPU (the lead, 2026-12-02).

A new architecture is often only in an engine's development builds: Inkling-2 (model type inkling2_loop) needs vLLM
0.35 nightly; vLLM 0.33.0, the launcher's pinned release, cannot load it. A zero-handholding run therefore walks a
ladder of candidate images, checks each on CPU (infra/launcher/vllm_app.servable: vLLM's own config loader and model
registry, the calls that failed), and takes the first that loads the model:

  1. what the knowledge base learned for this model type (a `reference` finding: the image a past run resolved);
  2. the launcher's pinned release (vLLM 0.33.0);
  3. the images the model's own vLLM recipe names (recipes.vllm.ai/<org>/<model>), plain tags before
     hardware-variant ones (cu134-nightly is a Rubin preview);
  4. vLLM nightly;
  5. Hugging Face Transformers in the nightly image (infra/launcher/hf_ref.py), for a model Transformers knows and no
     vLLM build serves: the fidelity oracle and its own noise band, but no performance bar (it is not a server);
  6. SGLang (the reference jobs do not serve it yet: listed, never chosen, and the report says so).

Every image is pinned by digest (the registry's manifest digest at resolution time), and the run records the exact
engine version and commit it ran; a development build is labelled nightly in the ledger and the report.
"""
from __future__ import annotations

import json
import re
import urllib.request

PINNED = ("vllm/vllm-openai:v0.33.0@sha256:"
          "d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e")  # infra/launcher/vllm_app.PINNED_IMAGE
NIGHTLY = "vllm/vllm-openai:nightly"
SGLANG = "lmsysorg/sglang:latest"
RECIPES = "https://recipes.vllm.ai"
UA = {"User-Agent": "arc-reference-resolver"}
ACCEPT = ", ".join(["application/vnd.oci.image.index.v1+json",
                    "application/vnd.docker.distribution.manifest.list.v2+json",
                    "application/vnd.docker.distribution.manifest.v2+json",
                    "application/vnd.oci.image.manifest.v1+json"])
IMAGE_RE = re.compile(r"\b(vllm/vllm-openai|lmsysorg/sglang):([A-Za-z0-9][\w.\-]{0,80})")


def recipe_images(repo: str, timeout: float = 20) -> dict:
    """The images the model's own vLLM recipe names (public page; nothing is sent but its URL)."""
    url = f"{RECIPES}/{repo}"
    try:
        html = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
    except Exception as e:  # noqa: BLE001 - no recipe is an answer, not an error
        return {"url": url, "images": [], "error": f"{type(e).__name__}: {e}"[:200]}
    text = html.decode(errors="replace")
    spec = recipe_speculative(text)
    seen: list[str] = []
    for m in IMAGE_RE.finditer(text):
        ref = f"{m.group(1)}:{m.group(2)}"
        if ref not in seen:
            seen.append(ref)
    plain = [r for r in seen if not re.match(r"^cu\d+-|^rocm|^cpu|^xpu|^tpu", r.split(":", 1)[1])]
    versions = sorted(set(re.findall(r"vLLM\s*(\d+\.\d+(?:\.\d+)?)\+", text)))
    return {"url": url, "images": plain + [r for r in seen if r not in plain], "min_versions": versions,
            "speculative_config": spec}


def recipe_speculative(text: str) -> dict | None:
    """The speculative-decoding config of the recipe's serve command (`--speculative-config '{...}'`), if it has one:
    the model's published serving setup, which the performance bar runs too (like for like with an engine that uses
    the same drafter). Only a JSON object naming a method counts."""
    import html as _html
    t = _html.unescape(text).replace('\\"', '"').replace('\\\\', '\\')
    for m in re.finditer(r"speculative-config['\"]?\s*[,\s]\s*['\"]?(\{[^{}]{2,400}\})", t):
        try:
            cfg = json.loads(m.group(1).replace('\\"', '"'))
        except ValueError:
            continue
        if isinstance(cfg, dict) and isinstance(cfg.get("method"), str):
            return cfg
    return None


def digest(ref: str, timeout: float = 20) -> str:
    """`repo:tag@sha256:...` for a Docker Hub image, from the registry's manifest digest now."""
    if "@sha256:" in ref:
        return ref
    repo, tag = ref.split(":", 1)
    tok = json.load(urllib.request.urlopen(
        f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull", timeout=timeout))["token"]
    req = urllib.request.Request(f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}", method="HEAD",
                                 headers={"Authorization": f"Bearer {tok}", "Accept": ACCEPT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = r.headers.get("Docker-Content-Digest")
    if not d or not d.startswith("sha256:"):
        raise ValueError(f"{ref}: the registry returned no digest")
    return f"{ref}@{d}"


def learned(model_type: str, findings: list) -> list[dict]:
    """Reference images the knowledge base holds for this model type (newest first)."""
    out = []
    for f in sorted(findings, key=lambda f: str(getattr(f, "date", "")), reverse=True):
        ref = (getattr(f, "structured", None) or {}).get("reference") or {}
        if ref.get("model_type") == model_type and ref.get("image"):
            out.append({"source": f"the knowledge base ({f.id})", "image": ref["image"],
                        "engine": ref.get("engine") or "vllm", "finding": f.id})
    return out


def bar_serve_args(recipe: dict, repo: str | None = None) -> list[str]:
    """`vllm serve` arguments the performance bar adds from the model's recipe: its published drafter, when the
    drafter ships in the checkpoint itself (no separate `model`, which the offline cache would not hold)."""
    spec = (recipe or {}).get("speculative_config")
    if not spec or (spec.get("model") and spec.get("model") != repo):
        return []
    return ["--speculative-config", json.dumps(spec, separators=(",", ":"))]


def bar_note(recipe: dict, repo: str | None = None) -> str | None:
    """Why the bar does not run the recipe's drafter, when the recipe has one it can't use."""
    spec = (recipe or {}).get("speculative_config")
    if spec and spec.get("model") and spec.get("model") != repo:
        return (f"the model's recipe also names a separate drafter model ({spec['model']}, {spec.get('method')}); "
                "the bar serves the checkpoint alone")
    return None


def ladder(repo: str, model_type: str, findings: list, recipe: dict | None = None) -> list[dict]:
    """The candidates in order, duplicates removed (by engine and image reference without its digest)."""
    rec = recipe if recipe is not None else recipe_images(repo)
    out = learned(model_type, findings)
    out.append({"source": "the launcher's pinned release", "image": PINNED, "engine": "vllm"})
    for ref in rec.get("images") or []:
        out.append({"source": f"the model's vLLM recipe ({rec.get('url')})",
                    "image": ref, "engine": "sglang" if ref.startswith("lmsysorg/") else "vllm"})
    out.append({"source": "vLLM nightly", "image": NIGHTLY, "engine": "vllm"})
    out.append({"source": "Hugging Face Transformers (no vLLM build serves the model)", "image": NIGHTLY,
                "engine": "transformers"})
    out.append({"source": "SGLang", "image": SGLANG, "engine": "sglang"})
    seen, uniq = set(), []
    for c in out:
        key = (c["engine"], c["image"].split("@", 1)[0])
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq


def is_nightly(image: str, version: str | None) -> bool:
    tag = image.split("@", 1)[0].split(":", 1)[-1]
    return "nightly" in tag or bool(version and re.search(r"\.dev\d+|\+g[0-9a-f]{7,}", version))


def checkpoint_weight_files(repo: str, revision: str | None) -> list[str]:
    """Every top-level safetensors file of the checkpoint (a drafter shipped with it included: Inkling-2's
    mtp.safetensors), from Hugging Face's listing. Empty when it can't be read (the preflight then checks nothing)."""
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, revision=revision, token=False)
    except Exception:  # noqa: BLE001
        return []
    return sorted(s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".safetensors")
                  and "/" not in s.rfilename)
