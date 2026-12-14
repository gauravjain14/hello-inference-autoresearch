"""Compare two settings of one model (GET /app/models/{slug}/compare?a=&b=; docs/app_ia.md job 13): at each load of
the sweep each setting's newest valid tok/s/GPU and interactivity against the reference's, side by side; each one's
quality checks and launch verdict; and how their configurations differ (the settings registry: engine fields,
environment switches, the engine commit measured). From model_results' own reading of the records; nothing is
interpolated, and a load one side has not measured is said so.
"""
from __future__ import annotations

from arc import model_results


def _flat(d: dict | None, prefix: str = "") -> dict:
    out: dict = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _registry(model: str) -> dict:
    import json
    from pathlib import Path
    from arc import ledger
    name = {
        "thinkingmachines/Inkling-2-Mini": "inkling2_mini.json",
        "deepseek-ai/DeepSeek-V4.1-Flash": "deepseek_v41.json",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214": "deepseek_v41.json",
    }.get(model)
    if not name:
        return {}
    for root in (ledger.ROOT, Path(__file__).resolve().parents[1]):
        f = root / "infra" / "launcher" / name
        if f.exists():
            return json.loads(f.read_text()).get("settings") or {}
    return {}


def compare(slug: str, a: str, b: str) -> dict:
    r = model_results.results(slug)
    model = r["model"]
    reg = _registry(model)
    for s in (a, b):
        if s not in reg and not any(c["setting"] == s for c in r["candidates"]):
            raise KeyError(s)
    sw = r.get("sweep") or {}
    ours, ref = sw.get("ours") or {}, sw.get("reference") or []
    loads = []
    for k in sw.get("loads") or []:
        pa = next((p for p in ours.get(a, []) if p["conc"] == k), None)
        pb = next((p for p in ours.get(b, []) if p["conc"] == k), None)
        pr = next((p for p in ref if p["conc"] == k), None)
        side = lambda p: {"tput_per_gpu": p["tput_per_gpu"], "p90_intvty": p.get("p90_intvty"), "source": p.get("source")} if p else None  # noqa: E731
        loads.append({"users": k, "a": side(pa), "b": side(pb), "reference": side(pr),
                      "ratio_a": round(pa["tput_per_gpu"] / pr["tput_per_gpu"], 3) if pa and pr else None,
                      "ratio_b": round(pb["tput_per_gpu"] / pr["tput_per_gpu"], 3) if pb and pr else None,
                      "b_over_a": round(pb["tput_per_gpu"] / pa["tput_per_gpu"], 3) if pa and pb else None})
    ea, eb = reg.get(a) or {}, reg.get(b) or {}
    fa, fb = _flat({"engine": ea.get("engine"), "env": ea.get("env")}), _flat({"engine": eb.get("engine"), "env": eb.get("env")})
    diff = [{"key": k, "a": fa.get(k), "b": fb.get(k)} for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)]
    same = len([k for k in set(fa) & set(fb) if fa[k] == fb[k]])

    def side(s: str, e: dict) -> dict:
        cands = [c for c in r["candidates"] if c["setting"] == s]
        head = next((c for c in cands if c["conc"] == model_results.HEADLINE_USERS), cands[0] if cands else None)
        groups = [g for g in r["quality"]["groups"] if g.get("setting") == s]
        return {"setting": s, "label": e.get("label") or next((x.get("label") for x in r["settings"] if x["name"] == s), None) or s,
                "gate": e.get("gate"), "engine_commit": (e.get("engine_commits") or {}).get("measured") if isinstance(e.get("engine_commits"), dict) else None,
                "launch_rule": (head or {}).get("launch_rule"), "quality": [{k: g.get(k) for k in ("title", "value", "config")} for g in groups],
                "cost": (head or {}).get("cost"), "from": e.get("from")}
    return {"model": model, "slug": slug, "a": side(a, ea), "b": side(b, eb), "loads": loads, "config_diff": diff, "config_same": same,
            "reference_engine": r.get("reference_engine"), "benchmark": sw.get("benchmark"),
            "settings": [{"name": x["name"], "label": x.get("label")} for x in r["settings"]]}
