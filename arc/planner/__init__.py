"""The deployment planner: phase 0 of every run, and POST /v1/plan.

Given a model (its Hugging Face config), a set of accelerators, a workload and an SLO, it searches GPU count, parallel
layout, PD and attention-FFN disaggregation and KV tiers, models each layout from first principles (memory, decode and
prefill rooflines, communication, the closed-loop operating point), and recommends layouts with plain-English reasons.
The efficiency factors are fitted to published measurements (calibrate.py), and the fit's error is reported with them.

    from arc import planner
    plan = planner.plan("deepseek-ai/DeepSeek-V4.1-Flash", ["H200", "B300", "GB300-NVL72"])

Modules: model (what a model costs), hardware (the catalog), workload (traffic and SLOs), config (layouts),
cost (the cost model), search (layouts and recommendations), explain (the reasons), calibrate (the fit).
"""
from __future__ import annotations

from dataclasses import asdict

from arc.planner import calibrate, hardware, model, search, workload


def plan(model_id: str, gpus: list[str] | None = None, wl: workload.Workload | None = None, slo: dict | None = None,
         max_gpus: int | None = None, revision: str | None = None) -> dict:
    m = model.load(model_id, revision)
    hws = [hardware.get(g) for g in (gpus or list(hardware.CATALOG))]
    c = calibrate.load()
    p = search.recommend(m, hws, wl or workload.AGENTX, c, slo, max_gpus)
    return {**asdict(p), "model_summary": model_summary(m), "calibration": calibrate.fit_summary(),
            "assumptions": ["precision as in the checkpoint; no extra quantization",
                            "speculative decoding fixed at the checkpoint's drafter: "
                            + (f"{m.drafter.method}, acceptance {m.drafter.acceptance}" if m.drafter else "none"),
                            "throughput counts input and output tokens (InferenceX's convention)",
                            "costs use the catalog's $/GPU-hour (Modal list price, or a labelled estimate)"]}


def model_summary(m: model.ModelSpec) -> dict:
    return {"name": m.name, "family": m.family, "layers": m.n_layers, "hidden": m.hidden,
            "moe": asdict(m.moe) if m.moe else None, "attention": m.attention.kind,
            "kv_bytes_per_token": m.attention.kv_bytes_per_token, "weights_gb": round(m.weight_bytes / 1e9, 1),
            "host_tables_gb": round(m.host_bytes / 1e9, 1), "active_params_b": round(m.active_params / 1e9, 2),
            "precision": m.precision, "drafter": asdict(m.drafter) if m.drafter else None,
            "max_context": m.max_context, "notes": list(m.notes)}
