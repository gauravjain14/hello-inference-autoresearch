"""The same lower bounds for Inkling-2-Mini on 1x H200 (docs/roofline_inkling.md). One GPU, so there is no network limit.

A step reads every weight it uses once. Inkling runs layers 6 to 17 three times per step (config loop_config), so those layers'
weights and experts are read three times. K = 7 draft tokens per step (engine/resin/deploy/models.py, inkling2-mini)."""
from __future__ import annotations

import json
import math

from arc.planner import roofline as R

K, VOCAB, HIDDEN, EXPERTS, TOPK = 7, 201_024, 2304, 128, 8
CHUNK_CHOICES = (2048, 4096, 8192)
from arc.fixed_benchmark import GOAL_LOADS  # noqa: E402

USERS, TOKENS = GOAL_LOADS, (8192, 100_000)  # the goal's loads (the owner, 2026-12-04: 1 to 16 users); prompts of 8k and 100k
# The distinct experts a layer visit reads, measured (KB inkling2-decode-distinct-experts-per-visit-h200-20261204: the
# router counted on every decode call, 1 user with 7 drafts = 8 rows, release-farfa-fsl-tier on 284bcaba): mean 30.3 at
# 8,192 tokens of context and 31.4 at 227,000, of 128 (uniform routing would give 51.6). Used for the rows it measured;
# other row counts keep the uniform estimate, said so on the row.
MEASURED_DISTINCT = {(8, 8192): 30.3, (8, 227_000): 31.4}
DISTINCT_SOURCE = "KB inkling2-decode-distinct-experts-per-visit-h200-20261204 (state/kb.jsonl)"
DECODE_CONTEXTS = {1: (8192, 227_000)}  # the 1-user decode rows, at the two contexts D-b1-1 measured
DECODE_CONTEXT = 8192  # every other decode row: each user's context, in tokens


def kv_model() -> dict:
    """KV-cache bytes a step reads, per layer kind, from the planner's attention model (arc/planner/model.py, from the
    config): the 8 global-layer visits read every context token (32,768 B per token), the 20 local visits their 1,024-
    token window (167.8 MB per sequence), and the drafter's one attention layer every context token (one global row,
    4,096 B). D-b1-1 measured the same (1 user, 227,000 tokens: global 7.438 GB, local 0.168, drafter 0.938)."""
    from arc.planner import model as PM
    m = PM.from_fixture("Inkling-2-Mini")
    t = json.loads((R.FIX / "Inkling-2-Mini.json").read_text())["config"]
    t = t.get("text_config", t)
    return {"per_token": m.attention.read_bytes_per_token, "per_seq": m.attention.read_fixed_per_seq,
            "drafter_per_token": 2 * int(t["num_key_value_heads"]) * int(t["head_dim"]) * 2.0, "source": m.attention.source}


def kv_bytes(phase: str, size: int, chunk: int, context: int | None) -> float:
    """KV bytes one step reads: decode, every user's cache at its context (and the drafter's); a prompt, each chunk
    the cache of the tokens before it."""
    kv = kv_model()
    if phase == "decode":
        ctx = context or DECODE_CONTEXT
        return size * (kv["per_token"] * ctx + kv["per_seq"] + kv["drafter_per_token"] * ctx)
    steps, total = math.ceil(size / chunk), 0.0
    for k in range(steps):
        total += kv["per_token"] * (k * chunk) + kv["per_seq"]
    return total
WHERE = "infra/launcher/registry.py resin_runner"  # what decides whether the product runs this model, GPU and count


def runs_today() -> dict:
    """The product's own verdict for Inkling-2-Mini on 1x H200: the registry's (deploy.models presets and qualifications,
    through resin_runner), as the parallelism table takes it (arc/planner/parallelism.py _registry_verdict). Never a line
    kept here by hand: until 2026-12-03 this file said "refused" (models.py:608) after the quality gate had passed."""
    from arc.planner.parallelism import _registry_verdict
    rr = _registry_verdict("Inkling-2-Mini", "H200", 1)
    if rr is None:
        return {"can": False, "why": "the registry could not be read", "where": WHERE}
    if rr.get("supported"):
        return {"can": True, "why": "the product offers it on 1x H200", "where": WHERE}
    return {"can": False, "why": f"the product does not offer it: {rr.get('reason')}", "where": WHERE}


class Model:
    def __init__(self) -> None:
        self.file = json.loads((R.FIX / "inkling_weights.json").read_text())
        self.layers, self.other = self.file["layers"], self.file["other"]
        lo = self.file["loop"]
        self.runs = [lo["num_passes"] if lo["core_start"] <= i < lo["core_end"] else 1 for i in range(24)]


def distinct_experts(rows: float, context: int | None) -> tuple[float, str]:
    """Different experts a layer visit reads for `rows` rows: measured where measured, else the uniform estimate."""
    v = MEASURED_DISTINCT.get((int(rows), int(context or 0)))
    if v is not None:
        return v, f"measured ({DISTINCT_SOURCE})"
    return R.distinct(rows * TOPK, EXPERTS), "uniform routing (not measured at these rows)"


def _experts(m: Model, i: int, rows: float, context: int | None = None) -> float:
    """Bytes of expert weights one run of layer i reads, for `rows` rows that each pick 8 of 128 experts."""
    n, _ = distinct_experts(rows, context)
    return n * m.layers[i]["experts"] / EXPERTS


def bound(m: Model, hw: dict, phase: str, size: int, chunk: int, context: int | None = None) -> dict:
    if phase == "decode":
        rows_v, rows_d, steps = (K + 1) * size, K * size, 1
        rows_run, tokens = rows_v, rows_v
        mtp, head_reads = m.other["mtp"], 1
    else:
        rows_run, steps, tokens = min(chunk, size), math.ceil(size / chunk), size
        rows_v, rows_d, mtp, head_reads = 1, 0, 0, 1
    mem = 0.0
    for i, l in enumerate(m.layers):
        mem += steps * m.runs[i] * (l["dense"] + _experts(m, i, rows_run, context if phase == "decode" else None))
    mem += mtp + m.other["unembed"] * head_reads  # the vocabulary head (once per step; in prefill once for the whole prompt)
    weights = mem
    kv = kv_bytes(phase, size, chunk, context)
    mem += kv
    fp8 = bf16 = 0.0
    tok = rows_v if phase == "decode" else tokens
    for i, l in enumerate(m.layers):
        bf16 += m.runs[i] * tok * l["dense"]  # 2 FLOPs per BF16 parameter, 2 bytes per parameter, so FLOPs = bytes
        fp8 += m.runs[i] * tok * TOPK * 2 * l["expert_params"]  # 2 FLOPs per parameter
    head = 2 * VOCAB * HIDDEN * (rows_v if phase == "decode" else 1)
    if phase == "decode":
        bf16 += 2 * rows_d * m.other["mtp"] / 2  # the draft layers' arithmetic
    vals_net = 0.0
    n_e, how = distinct_experts(rows_run, context if phase == "decode" else None)
    inputs = {"users" if phase == "decode" else "tokens": size, "chunk": chunk, "steps": steps, "verify_rows" if phase == "decode" else "rows_per_chunk": rows_v if phase == "decode" else rows_run,
              "distinct_experts_per_layer": round(n_e, 1), "distinct_experts_from": how,
              **({"context": context or (DECODE_CONTEXT if phase == "decode" else None)}),
              "weights_GB": round(weights / 1e9, 3), "kv_GB": round(kv / 1e9, 3)}
    fp8_rate, bf16_rate = R._rate(hw, "fp8_tflops"), R._rate(hw, "bf16_tflops")
    comp = None if not fp8_rate else R._ms(fp8, fp8_rate) + (R._ms(bf16 + head, bf16_rate) or 0.0)
    vals = {"memory": R._ms(mem, R._rate(hw, R.MEMORY_RATE)), "compute": comp, "network": vals_net}
    known = {k: v for k, v in vals.items() if v is not None}
    best = max(known, key=known.get)
    return {"bounds_ms": {k: {"value": None if v is None else round(v, 4), "formula": R.FORMULAS[k], "inputs": {**inputs, "memory_GB": round(mem / 1e9, 2)}, "label": "calculated"} for k, v in vals.items()},
            "bound_ms": round(known[best], 4), "binds": best}


def build(hw: dict | None = None, now: str | None = None, commit: str | None = None) -> dict:
    hw = hw or R.hardware("H200", 1)
    m = Model()
    meas = json.loads((R.FIX / "inkling_measured.json").read_text())["rows"]
    rows = []
    today = runs_today()
    def add(layout, phase, size, chunk, context=None):
        key = {"users": size} if phase == "decode" else {"tokens": size}
        b = bound(m, hw, phase, size, chunk, context)
        own = [x for x in meas if x["layout"] == layout and x["phase"] == phase and x["size"] == size
               and (context is None or x.get("context") == context)]
        best = min(own, key=lambda x: x["ms"]) if own else None
        rows.append({"id": f"{layout}/{phase}/{size}" + (f"@{context}" if context else ""), "layout": layout,
                     **({"context": context} if context else {}), "split": {"tp": 1, "attn_dp": 1, "cp": 1, "ep": 1, "replicas": 1, "chunk": chunk},
                     "runs_today": dict(today), "phase": phase, **key, "draft_k": K if phase == "decode" else None, **b,
                     "measured_ms": {"value": None, "label": "not measured", "mode": None, "commit": None, "source": None} if best is None else
                     {"value": best["ms"], "label": "measured", "mode": best["mode"], "commit": best["commit"], "source": best["source"]},
                     "measured_all": own, "gap_x": None if best is None else round(best["ms"] / b["bound_ms"], 2)})
    for u in USERS:
        for ctx in DECODE_CONTEXTS.get(u, (None,)):
            add("1 GPU", "decode", u, 8192, ctx)
    for chunk in CHUNK_CHOICES:
        for t in TOKENS:
            add(f"1 GPU, chunk {chunk:,}", "prefill", t, chunk)
    below = [r["id"] for r in rows if r["phase"] == "decode" and r["bound_ms"] < R.QUESTION_MS]
    import datetime as _dt
    import subprocess
    return {"schema": R.SCHEMA, "generated": now or _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "commit": commit or (subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=R.ROOT, capture_output=True, text=True).stdout.strip() or None),
            "model": {"name": "thinkingmachines/Inkling-2-Mini", "revision": m.file["revision"], "config": "loop layers 6-17 run 3 times; K = 7 drafts", "weights": m.file["source"]},
            "hardware": {"gpu": "H200", "count": 1, "quantities": hw, "note": "no H200 hardware measurement is stored; every value below is the datasheet's, which is an upper limit, so the bounds are lower limits"
                         if not any(q["label"] == "measured" for q in hw.values()) else "measured values come from the knowledge base"},
            "assumptions": ["experts: the distinct experts a layer visit reads, measured for 1 user with 7 drafts (8 rows: 30.3 at "
                            "8k context, 31.4 at 227k, of 128); other row counts assume uniform routing, which overstates "
                            "the experts read when the rows share experts", "KV-cache reads are counted per layer kind "
                            "(arc/planner/model.py's attention, which D-b1-1's measured bytes match): global visits read "
                            "every context token, local visits their window, the drafter one global row; decode rows "
                            "without a stated context are at 8,192 tokens per user; a prompt's chunks each read the cache "
                            "before them", "each weight is read once per layer run, and layers 6-17 run 3 times per step",
                            "the vocabulary head is counted once per step", "FP4 experts are multiplied at the FP8 peak rate, which is faster than H200 can do it",
                            "one prompt runs alone; no drafts are used in the prompt part"],
            "rows": rows, "rankings": R.rankings(rows), "target": {"question_ms": R.QUESTION_MS, "rows_that_can_be_below_by_bound": below},
            "sources": {"bounds": "arc/planner/roofline_inkling.py (calculated)", "measured": "arc/planner/fixtures/inkling_measured.json (each row names its file)", "weights": "arc/planner/fixtures/inkling_weights.json"}}


def main() -> int:
    d = build()
    out = R.ROOT / "runs" / "inkling-2-mini-h200x1" / "analysis" / "roofline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=1))
    lines = ["# Roofline: Inkling-2-Mini on 1x H200", "", f"Lower bounds next to what was measured. {d['hardware']['note']}.", "",
             "Same method as `docs/roofline.md`. Layers 6 to 17 run 3 times per step, so they are read 3 times.", "",
             "| step | size | memory | compute | bound (which) | measured | gap | file |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in d["rows"]:
        b = r["bounds_ms"]
        lines.append(f"| {r['layout']}, {r['phase']} | {r.get('users') or r.get('tokens'):,} | {R._ms_txt(b['memory']['value'])} | {R._ms_txt(b['compute']['value'])} | {R._ms_txt(r['bound_ms'])} ({r['binds']}) | "
                     f"{R._ms_txt(r['measured_ms']['value']) if r['measured_ms']['value'] else 'not measured'} | {'-' if r['gap_x'] is None else str(r['gap_x']) + 'x'} | {r['measured_ms']['source'] or ''} |")
    lines += ["", "**Can a step go below 6 ms?** Decode rows whose bound is below 6 ms: " + (", ".join(d["target"]["rows_that_can_be_below_by_bound"]) or "none") + "."]
    (R.ROOT / "docs" / "roofline_inkling.md").write_text("\n".join(lines) + "\n")
    print(f"{len(d['rows'])} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
