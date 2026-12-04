"""v0.5's bound for each situation the profile phase measures (stage v1, docs/inkling_v05_v1.md): the shape of each step a
scenario records (users decoding at a context, a prompt chunk at a depth, or both), and the bound of that one step from
arc.planner.parallelism.one_step, with its parts. Calculated, never measured. Any model the planner can read; the split is the
engine's own layout (attn_dp, cp, attn_tp, ep).

The shapes are the ones the profile worker records (infra/launcher/profile_worker.py): a decode window holds `batch` replies
at `prompt_tokens` of context (the context grows during the window, so this is the smallest: still a bound); a prompt window
is one step at step index k of the read (depth = k x chunk into its prompt, prompts read one after another); a mixed window
is the prompt's read with the replies decoding beside it, one bound per step, averaged."""
from __future__ import annotations

import math

from arc.planner import parallelism as par


def split_of(topology: dict | None) -> par.Split:
    """The planner's split for an engine layout {attn_dp, cp, attn_tp, ep}: the engine's context parallel copies decode
    rows and the cache (CP rows of the table)."""
    t = topology or {}
    tp, cp, dp, ep = (int(t.get(k) or 1) for k in ("attn_tp", "cp", "attn_dp", "ep"))
    return par.Split(tp, cp, dp, ep, 1, cp_copy=cp > 1)


def prompt_windows(prompt_tokens: int, batch: int, chunk: int, windows: int = 1) -> list[int]:
    """The step indices of a prompt scenario's windows: evenly spaced over the read (the worker's own rule)."""
    total = max(1, -(-prompt_tokens * batch // chunk))
    return sorted({max(0, int((i + 0.5) * total / windows)) for i in range(windows)})


def window_shapes(s: dict, chunk: int, steps: int = 40) -> list[dict]:
    """The step shapes of scenario `s` (profile_phase.scenarios), one per bound to average."""
    kind, batch, prompt = s["kind"], int(s["batch"]), int(s["prompt_tokens"])
    if kind == "decode":
        return [{"users": batch, "ctx": prompt}]
    if kind == "prefill":
        out = []
        for k in prompt_windows(prompt, batch, chunk, int(s.get("windows", 1))):
            depth = (k * chunk) % prompt
            rows = min(chunk, prompt - depth)
            out.append({"rows": rows, "depth": depth, "last": depth + rows >= prompt, "step_index": k})
        return out
    if kind == "mixed":  # replies (512 tokens of context, or reply_tokens) decoding while one long prompt is read, chunk by
        # chunk; a window longer than the read holds plain decode steps after it
        reads, ctx = math.ceil(prompt / chunk), int(s.get("reply_tokens") or 512)
        return [{"users": batch, "ctx": ctx, "rows": min(chunk, prompt - i * chunk), "depth": i * chunk,
                 "last": i == reads - 1, "step_index": i} if i < reads else {"users": batch, "ctx": ctx, "step_index": i}
                for i in range(steps)]
    return []  # queueing: no window, its numbers are times to first token


def bound(model: str, gpu: str, count: int, topology: dict | None, shapes: list[dict]) -> dict | None:
    """The mean bound over `shapes` (each one step), with each shape's own; None when there is no shape."""
    if not shapes:
        return None
    w, mach = par.work(model), par.machine_for(gpu, count)
    hw, s = par.hardware(mach), split_of(topology)
    each = [par.one_step(w, s, mach, hw, **{k: v for k, v in x.items() if k != "step_index"}) for x in shapes]
    n = len(each)
    mean = lambda f: round(sum(f(e) for e in each) / n, 4)  # noqa: E731
    parts = {q: (None if each[0]["parts_ms"][q] is None else
                 {k: mean(lambda e, q=q, k=k: e["parts_ms"][q][k]) for k in each[0]["parts_ms"][q]}) for q in ("memory", "compute")}
    bounds = {q: (None if each[0]["bounds_ms"][q] is None else mean(lambda e, q=q: e["bounds_ms"][q]))
              for q in ("memory", "compute", "network")}
    return {"bound_ms": mean(lambda e: e["bound_ms"]), "bounds_ms": bounds, "parts_ms": parts,
            "binds": max(((q, v) for q, v in bounds.items() if v is not None), key=lambda x: x[1])[0],
            "shapes": [{**x, "bound_ms": e["bound_ms"], "binds": e["binds"]} for x, e in zip(shapes, each)],
            "hardware": {k: {"value": v.get("value"), "label": v.get("label"), "finding": v.get("finding_id")}
                         for k, v in hw.items() if isinstance(v, dict) and k in ("hbm_read_tbs", "bf16_tflops", "fp8_tflops")},
            "formula": "arc.planner.parallelism.one_step per step, averaged over the scenario's steps (calculated)"}


def table(model: str, gpu: str, count: int, topology: dict | None, scenarios: list[dict], chunk: int) -> list[dict]:
    """One row per scenario: its id, what it is, its step shapes and v0.5's bound."""
    out = []
    for s in scenarios:
        shapes = window_shapes(s, chunk)
        b = bound(model, gpu, count, topology, shapes)
        out.append({"id": s["id"], "kind": s["kind"], "batch": s["batch"], "prompt_tokens": s["prompt_tokens"],
                    "chunk": chunk, "bound": b, "why_none": None if b else "no engine step is recorded (times to first token only)"})
    return out
