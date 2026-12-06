"""Extract authoritative reference modeling source code from a run's resolved vLLM/Transformers container (0 GPUs).

When an unseen HF checkpoint ships no `modeling_*.py` in its repo (its architecture lives inside the reference
vLLM nightly or recipe image), Arc's port lane calls this lightweight CPU-only Modal job to stage the exact
reference Python source files read-only into `runs/<rid>/checkpoint_meta/reference_code/`.

Usage:
    python -m infra.launcher.extract_ref_code --image <vllm_image@sha256:...> --config <config.json> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import modal

def _argv_flag(name: str) -> str | None:
    for i, a in enumerate(sys.argv[1:], 1):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(f"{name}="):
            return a.split("=", 1)[1]
    return None


IMAGE_REF = _argv_flag("--image") or os.environ.get(
    "ARC_REF_IMAGE",
    "vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e",
)
APP_NAME = os.environ.get("ARC_JOB_APP", "neon-arc-extract-ref-code")

app = modal.App(APP_NAME)
image = (
    modal.Image.from_registry(
        IMAGE_REF,
        setup_dockerfile_commands=["RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && python --version"],
    )
    .entrypoint([])
)


def _stems_from_config(cfg: dict) -> list[str]:
    """Derive generic architecture filename stems from HF config.json (no model-specific hardcoding)."""
    raw: list[str] = []
    for key in ("model_type",):
        v = cfg.get(key)
        if isinstance(v, str) and v:
            raw.append(v)
    tc = cfg.get("text_config")
    if isinstance(tc, dict) and isinstance(tc.get("model_type"), str):
        raw.append(tc["model_type"])
    for a in cfg.get("architectures") or []:
        if isinstance(a, str) and a:
            # CamelCase -> snake tokens, strip common suffixes
            base = re.sub(r"(ForConditionalGeneration|ForCausalLM|Model|LMHeadModel)$", "", a)
            snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", base).lower()
            raw.append(snake)
    stems: list[str] = []
    for s in raw:
        s_clean = re.sub(r"[^a-z0-9_]", "_", s.lower()).strip("_")
        for cand in (s_clean, s_clean.split("_")[0]):
            if len(cand) >= 3 and cand not in stems:
                stems.append(cand)
    return stems


@app.function(image=image, cpu=2.0, memory=8192, timeout=300)
def collect_code(cfg: dict, max_total_bytes: int = 2_500_000) -> dict:
    """Inspect vLLM & transformers inside the reference container and return matching model source files."""
    import importlib
    import inspect
    from pathlib import Path as _P

    archs = [str(a) for a in (cfg.get("architectures") or []) if a]
    stems = _stems_from_config(cfg)
    found: dict[str, bytes] = {}
    notes: list[str] = []
    total = 0

    def add_file(prefix: str, root: _P, fp: _P) -> None:
        nonlocal total
        if not fp.is_file() or fp.suffix != ".py":
            return
        try:
            rel = str(fp.resolve().relative_to(root.resolve()))
        except ValueError:
            rel = fp.name
        key = f"{prefix}/{rel}"
        if key in found:
            return
        data = fp.read_bytes()
        if len(data) > 400_000 or total + len(data) > max_total_bytes:
            return
        found[key] = data
        total += len(data)

    # 1. Exact architecture resolution via vLLM ModelRegistry (including MTP / speculative variants & plugins)
    vllm_root = None
    try:
        import vllm
        vllm_root = _P(vllm.__file__).resolve().parent
        notes.append(f"vllm {getattr(vllm, '__version__', '?')}")
        try:
            from vllm.plugins import load_general_plugins
            load_general_plugins()
        except Exception as pe:
            notes.append(f"plugins: {type(pe).__name__}: {str(pe)[:100]}")
        from vllm.model_executor.models.registry import ModelRegistry
        # Resolve directly from ModelRegistry.models / _models to stay compatible across vLLM versions
        reg_map = getattr(ModelRegistry, "models", None) or getattr(ModelRegistry, "_models", None) or {}
        want_archs: list[str] = list(archs)
        for reg_arch in sorted(reg_map.keys()):
            low = reg_arch.lower()
            if reg_arch not in want_archs and any(st in low for st in stems):
                want_archs.append(reg_arch)
        notes.append(f"reg_matches={want_archs}")
        for arch in want_archs:
            try:
                entry = reg_map.get(arch)
                mod_name = getattr(entry, "module_name", None) if entry is not None else None
                cls_obj = getattr(entry, "model_cls", None) if entry is not None else None
                if not mod_name and isinstance(entry, tuple) and len(entry) >= 1:
                    mod_name = f"vllm.model_executor.models.{entry[0]}"
                src = None
                if mod_name:
                    mod = importlib.import_module(mod_name)
                    src = inspect.getsourcefile(mod)
                elif cls_obj is not None:
                    src = inspect.getsourcefile(cls_obj)
                else:
                    cls, _ = ModelRegistry.resolve_model_cls(arch)
                    src = inspect.getsourcefile(cls)
                if src:
                    fp = _P(src).resolve()
                    in_vllm = fp.is_relative_to(vllm_root)
                    pkg_root = vllm_root if in_vllm else fp.parent
                    pkg_prefix = "vllm" if in_vllm else f"vllm_plugin/{fp.parent.name}"
                    add_file(pkg_prefix, pkg_root, fp)
                    if not in_vllm:
                        # External plugin package: include sibling .py files (e.g. MTP / indexer / layer helpers)
                        for sib in sorted(fp.parent.rglob("*.py")):
                            add_file(pkg_prefix, pkg_root, sib)
                    # Also follow same-package relative imports (e.g. from .qwen4_... import ...)
                    text = fp.read_text(errors="replace")
                    for m in re.finditer(r"from\s+\.([A-Za-z0-9_.]+)\s+import", text):
                        mod_rel = m.group(1).replace(".", "/")
                        for cand in (fp.parent / f"{mod_rel}.py", fp.parent / mod_rel / "__init__.py"):
                            add_file(pkg_prefix, pkg_root, cand)
                    for m in re.finditer(r"from\s+(vllm\.[A-Za-z0-9_.]+)\s+import", text):
                        mname = m.group(1)
                        if any(st in mname.lower() for st in stems) or any(
                            kw in mname.lower() for kw in ("indexer", "hyper", "ple", "ngram", "engram", "gdn", "deltanet", "sparse", "mla", "mrope", "mtp")
                        ):
                            try:
                                mod = importlib.import_module(mname)
                                ms = inspect.getsourcefile(mod)
                                if ms:
                                    add_file("vllm", vllm_root, _P(ms).resolve())
                            except Exception:
                                pass
            except Exception as e:
                notes.append(f"resolve {arch}: {type(e).__name__}: {str(e)[:120]}")
    except Exception as e:
        notes.append(f"vllm import: {type(e).__name__}: {str(e)[:120]}")

    # 2. Scan vllm model_executor/models + layers + spec_decode for stem-matching or MTP files
    if vllm_root:
        for sub in ("model_executor/models", "model_executor/layers", "attention", "v1/spec_decode", "spec_decode"):
            sdir = vllm_root / sub
            if not sdir.is_dir():
                continue
            for fp in sorted(sdir.rglob("*.py")):
                low = str(fp.relative_to(vllm_root)).lower()
                if any(st in low for st in stems) or ("spec_decode" in sub and "mtp" in low):
                    add_file("vllm", vllm_root, fp)
        # Also catch files in model_executor/models whose filename differs from stem but defines a stem arch/MTP
        mdir_v = vllm_root / "model_executor" / "models"
        if mdir_v.is_dir():
            for fp in sorted(mdir_v.glob("*mtp*.py")):
                try:
                    txt = fp.read_text(errors="replace").lower()
                except OSError:
                    continue
                if any(st in txt for st in stems):
                    add_file("vllm", vllm_root, fp)

    # 3. Scan transformers/models/<stem*> if present
    try:
        import transformers
        tf_root = _P(transformers.__file__).resolve().parent
        notes.append(f"transformers {getattr(transformers, '__version__', '?')}")
        mdir = tf_root / "models"
        if mdir.is_dir():
            for child in sorted(mdir.iterdir()):
                if child.is_dir() and any(st in child.name.lower() for st in stems):
                    for fp in sorted(child.glob("*.py")):
                        add_file("transformers", tf_root, fp)
    except Exception as e:
        notes.append(f"transformers scan: {type(e).__name__}: {str(e)[:120]}")

    return {
        "files": {k: v.decode("utf-8", errors="replace") for k, v in found.items()},
        "stems": stems,
        "architectures": archs,
        "notes": notes,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with app.run():
        res = collect_code.remote(cfg)
    files = res.get("files") or {}
    for rel, text in files.items():
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
    meta = {k: v for k, v in res.items() if k != "files"}
    meta["file_list"] = sorted(files.keys())
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({"count": len(files), "files": sorted(files.keys()), "notes": res.get("notes")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
