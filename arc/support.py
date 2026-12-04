"""Can Resin run this model on this GPU, and if not, exactly what is missing (docs/researcher_spec.md, v0).

    gaps(cfg, gpu) -> {"parts": [...], "missing": [...], "summary": "..."}

Each part of the model is compared with what Resin's presets already run (arc/kb/resin_presets.json, read from their own
configs): the model family (a runner), attention, the mixture of experts, the weight format, and a kernel for this GPU's
architecture. A part is "available" when a preset of another family has it on a GPU of the same architecture (a starting
point for the port, not a promise that it fits unchanged), "other_gpu" when Resin has it only on another architecture,
and "missing" when no preset has it. The port lane gets this list as its brief."""
from __future__ import annotations

import json
from pathlib import Path

from arc.kb.registry import model_features

PRESETS = Path(__file__).parent / "kb" / "resin_presets.json"
ARCH = {"H100": "sm90", "H200": "sm90", "B200": "sm100", "B300": "sm100", "A100-80GB": "sm80", "RTX-PRO-6000": "sm120",
        "L40S": "sm89"}


def presets() -> dict:
    return json.loads(PRESETS.read_text())["presets"]


def _text(cfg: dict) -> dict:
    return cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg


def features(cfg: dict) -> dict:
    """model_features plus the layer kinds and the weight format."""
    t = _text(cfg or {})
    f = model_features(cfg or {})
    f["model_type"] = cfg.get("model_type") or t.get("model_type")
    f["architectures"] = cfg.get("architectures") or []
    f["layer_types"] = sorted(set(t.get("layer_types") or []))
    f["torch_dtype"] = t.get("torch_dtype") or t.get("dtype") or cfg.get("torch_dtype")
    return f


def _weights(f: dict) -> str:
    return f.get("quant") or f.get("torch_dtype") or "unknown"


def _kinds(f: dict) -> list[str]:
    return list(dict.fromkeys([f["attention"]] + (["sliding window"] if f.get("sliding_window") else []) + (
        ["indexer (sparse)"] if f.get("indexer") else []) + [k.replace("_", " ") for k in f.get("layer_types") or []
                                                              if k not in ("full_attention", "sliding_attention")]))


def _attention(f: dict) -> str:
    return ", ".join(_kinds(f))


def _covers(preset: dict, f: dict) -> bool:
    """The preset runs every kind of attention layer the model has (a sliding-window kernel also runs full attention)."""
    return set(_kinds(f)) <= set(_kinds(features_of(preset)))


def _part(name: str, has: str, matches: list[tuple[str, str]], arch: str, gpu: str) -> dict:
    """matches: (preset, its GPU) that have the same thing."""
    here = list(dict.fromkeys(f"{p} ({g})" for p, g in matches if ARCH.get(g) == arch))
    other = list(dict.fromkeys(f"{p} ({g})" for p, g in matches if ARCH.get(g) != arch))
    status = "available" if here else "other_gpu" if other else "missing"
    where = (f"Resin has it on {arch}: {', '.join(here)}" if here else
             f"Resin has it only on other GPUs: {', '.join(other)}" if other else f"no Resin preset has it")
    return {"part": name, "model_has": has, "status": status, "resin": where, "gpu": gpu}


def gaps(cfg: dict, gpu: str, qualified: dict | None = None) -> dict:
    """qualified: {preset: [more GPUs it is qualified on]} (deploy.models.QUALIFICATIONS); a preset counts on those too."""
    f, arch, ps = features(cfg), ARCH.get(gpu), presets()
    rows = [(n, p, g) for n, p in ps.items() for g in [p["gpu"], *((qualified or {}).get(n) or [])]]
    parts = [
        _part("model family (a runner)", f"{f['model_type']} {'/'.join(f['architectures'])}",
              [(n, g) for n, p, g in rows if p["model_type"] == f["model_type"]], arch, gpu),
        _part("attention", _attention(f),
              [(n, g) for n, p, g in rows if _covers(p, f)], arch, gpu),
    ]
    if f.get("moe"):
        parts.append(_part("mixture of experts", f"{f['experts']} experts, {f['experts_per_token']} per token, weights "
                           f"{_weights(f)}", [(n, g) for n, p, g in rows if p.get("moe") and _weights(features_of(p)) == _weights(f)],
                           arch, gpu))
    parts.append(_part("weight format", _weights(f), [(n, g) for n, p, g in rows if _weights(features_of(p)) == _weights(f)],
                       arch, gpu))
    parts.append(_part(f"kernels for this GPU ({arch or 'unknown architecture'})", gpu,
                       [(n, g) for n, p, g in rows], arch, gpu))
    missing = [p for p in parts if p["status"] != "available"]
    summary = ("nothing: a preset runs this model family on this GPU" if not missing else
               "; ".join(f"{p['part']}: {p['model_has']} ({p['resin']})" for p in missing))
    return {"features": f, "arch": arch, "parts": parts, "missing": missing, "summary": summary}


def features_of(preset: dict) -> dict:
    return {**preset, "layer_types": preset.get("layer_types") or []}


def snapshot(out: Path = PRESETS) -> dict:
    """Read every Resin CUDA preset's config.json at its pinned revision (network) and write the table."""
    import sys

    from arc import feasibility
    from infra.launcher.registry import RESIN
    sys.path.insert(0, str(RESIN))
    from deploy import models as M  # noqa: E402
    keep = ("family", "repo", "revision", "gpu", "model_type", "architectures", "attention", "indexer", "sliding_window",
            "layer_types", "moe", "experts", "experts_per_token", "quant", "torch_dtype")
    rows = {}
    for n, s in M.MODEL_SPECS.items():
        if s.backend != "cuda":
            continue
        cfg, _ = feasibility._fetch(s.checkpoint.repo_id, s.checkpoint.revision)
        rows[n] = {k: v for k, v in {**features(cfg), "family": s.family, "repo": s.checkpoint.repo_id,
                                     "revision": s.checkpoint.revision, "gpu": s.gpu}.items() if k in keep}
    data = {**json.loads(out.read_text()), "presets": rows} if out.exists() else {"presets": rows}
    out.write_text(json.dumps(data, indent=1) + "\n")
    return data
