"""Roofline lower bounds for DeepSeek-V4.1-Flash on 4x H200, next to what was measured (docs/roofline.md).

A bound is work that can't be skipped divided by a speed that can't be exceeded. Three limits, each in ms:
  memory   weight bytes one GPU must read / its memory bandwidth
  compute  matrix FLOPs one GPU must do / its peak FLOP rate
  network  bytes one GPU must send / its link speed
The bound is the largest of the three. Work not counted (reading the cache, scoring the index, sampling, launching kernels,
waiting) only makes real steps longer, so the bound stays a bound.

Hardware numbers come from arc.hwprofile: the knowledge base's measured findings when there are any, else the datasheet,
labelled. Nothing in this file is measured. Measured times are read from arc/planner/fixtures/roofline_measured.json, whose
every row names its source.

    python -m arc.planner.roofline            rebuilds runs/dsv41-h200/analysis/roofline.json and docs/roofline.md
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIX = Path(__file__).parent / "fixtures"
SCHEMA = "arc.roofline/1"
MODEL, GPU, COUNT = "deepseek-ai/DeepSeek-V4.1-Flash", "H200", 4
K = 5  # draft tokens per step: the engine's setting
from arc.fixed_benchmark import GOAL_LOADS  # noqa: E402

DECODE_USERS, PREFILL_TOKENS = GOAL_LOADS, (8_192, 100_000)  # the goal's loads (1 to 16 users); prompts of 8k and 100k
TARGET_MS, QUESTION_MS = 13.8, 6.0
# a decode step reads the weights and writes little, so its memory bound divides by the read bandwidth (torch.sum's stream),
# not by the copy bandwidth (which counts a write for every byte read)
MEMORY_RATE = "hbm_read_tbs"
LAYERS, FULL_LAYERS, TAIL_ROWS, HIDDEN_BYTES = 40, 21, 140, 5120 * 2  # a row's hidden state on a link is BF16

ASSUMPTIONS = [
    "experts are picked uniformly at random. Real routing may be skewed, so a step can touch fewer different experts than the "
    "expected number used here: the memory bound for a decode step is then not a strict lower bound.",
    "each weight is read once per step at its stored size: FP8 weights 1 byte, the experts 0.53 bytes per parameter with scale.",
    "the KV cache is read once per step: every user's compressed and indexed rows (1,584 B per context token) and every "
    "layer's 128-token window (arc/planner/model.py, lane A's measured layout), split over the CP group, replicated under "
    "TP; decode rows are at 8,192 tokens of context per user; a prompt's chunks each read the cache before them.",
    "the vocabulary head is counted once per step, not once for verify and once for drafts.",
    "the experts' FP4 weights are multiplied at the FP8 peak rate. H200 has no FP4 unit, so this is faster than it can go.",
    "a prefill uses the engine's bounded replay: layers 0-20 run on every prompt token, layers 21-39 on the last 140.",
    "a decode step has 6 verify rows and 5 draft rows per user.",
    "the hidden state travels as BF16; the sending and receiving directions of a link overlap fully.",
    "one prompt runs alone in a prefill row. ADP4 gives it one GPU's attention; the other layouts spread it.",
    "TP rows assume the engine had TP, which it does not (see runs_today).",
]


@dataclass(frozen=True)
class Split:
    name: str
    tp: int  # GPUs that share every attention matrix
    attn_dp: int  # separate attention copies
    cp: int  # GPUs that share one prompt's rows
    ep: int  # GPUs the experts are spread over, inside one copy
    replicas: int  # separate engine copies
    chunk: int
    can: bool
    why: str
    where: str


RUNNER = "engine/resin/models/cuda/resin_models_cuda/deepseek_v41/cuda.py:323"
SPLITS = (
    Split("TP4 + EP4 (InferenceX, Baseten)", 4, 1, 1, 4, 1, 4096, False, "the engine's DeepSeek runner has attn_tp=False", RUNNER),
    Split("ADP4 + EP4", 1, 4, 1, 4, 1, 2048, True, "one attention copy per GPU; the gated setting uses it", "infra/launcher/deepseek_v41.json settings.gated"),
    Split("CP4 + EP4, chunk 2,048", 1, 1, 4, 4, 1, 2048, True, "one prompt's rows over 4 GPUs; this chunk is not in the product file", "runs/dsv41-h200/ledger/stack.jsonl line 1 (cp4-lc)"),
    Split("CP4 + EP4, chunk 4,096 (ours)", 1, 1, 4, 4, 1, 4096, True, "frozen-1203 and frozen-1203-a use it", "infra/launcher/deepseek_v41.json settings.frozen-1203"),
    Split("CP4 + EP4, chunk 8,192", 1, 1, 4, 4, 1, 8192, True, "ran in hand runs; not in the product file", "runs/dsv41-h200/ledger/stack.jsonl line 4"),
    Split("CP4 + EP4, chunk 16,384", 1, 1, 4, 4, 1, 16384, True, "the engine would accept the chunk size; never run", "no run"),
    Split("DP2 x CP2 + EP4", 1, 2, 2, 4, 1, 4096, True, "the layout list allows it; never measured", "infra/launcher/deepseek_v41.json layouts"),
    Split("TP2 + EP2, 2 replicas", 2, 1, 1, 2, 2, 4096, False, "the engine's DeepSeek runner has attn_tp=False", RUNNER),
)


def distinct(picks: float, n: int) -> float:
    """Expected number of different experts among `picks` uniform choices out of `n`."""
    return n * (1 - (1 - 1 / n) ** picks) if picks else 0.0


def hardware(gpu: str = GPU, count: int = COUNT) -> dict:
    """Every quantity, with where it came from."""
    from arc import hwprofile, kb
    meas = hwprofile.measured(gpu, count, max_age_days=3650, recs=kb.load())
    out = {}
    for q, e in hwprofile.resolve(gpu, count, meas).items():
        is_meas = e.get("source") == "measured"
        out[q] = {"value": e.get("value"), "unit": hwprofile.QUANTITIES[q][0], "label": "measured" if is_meas else ("datasheet" if e.get("value") else "unknown"),
                  "finding_id": e.get("ref") if is_meas else None,
                  "source": f"knowledge base finding {e.get('ref')}" if is_meas else ("arc/planner/hardware.py, vendor datasheet peak" if e.get("value") else "not known")}
    return out


class Model:
    """The bytes and the arithmetic the model needs, from the checkpoint's own tensor sizes."""

    def __init__(self) -> None:
        self.file = json.loads((FIX / "deepseek_v41_weights.json").read_text())
        lay = [self.file["layers"][f"layers.{i}"] for i in range(LAYERS)]
        mtp = [self.file["layers"][f"mtp.{i}"] for i in range(3)]
        dense = lambda x: x["dense_other"] + x["shared"]  # noqa: E731
        self.dense_full = [dense(x) for x in lay]
        self.dense_mtp = sum(dense(x) for x in mtp)
        self.head = self.file["other"]["head"]
        self.expert_bytes = lay[0]["experts"] / 384
        self.mtp_expert_bytes = mtp[0]["experts"] / 128
        self.expert_params = 3 * 2304 * 5120
        self.attn_params = 1280 * 5120 + 1280 * 32768 + 512 * 5120 + 8192 * 4096 + 8192 * 5120  # wq_a, wq_b, wkv, wo_a, wo_b

    def flops_per_row(self) -> dict:
        """FP8 FLOPs of one row through one target layer, and BF16 ones of the vocabulary head (one row)."""
        attn, shared, experts = 2 * self.attn_params, 2 * self.expert_params, 2 * 6 * self.expert_params
        return {"attn": attn, "shared": shared, "experts": experts, "head": 2 * 129280 * 5120}


def _rate(hw: dict, q: str) -> float | None:
    return None if not hw[q]["value"] else hw[q]["value"] * (1e12 if q in ("hbm_tbs", "hbm_read_tbs", "hbm_copy_tbs", "bf16_tflops", "fp8_tflops", "fp4_tflops") else 1e9)


def _ms(bytes_or_flops: float, rate: float | None) -> float | None:
    return None if not rate else bytes_or_flops / rate * 1e3


def _net(sp: Split, rows: float, kind: str) -> float:
    """Bytes one GPU sends in one layer."""
    if sp.tp > 1:  # every row is on every GPU of the copy: one ring all-reduce for attention, one for the experts
        return 2 * (2 * (sp.tp - 1) / sp.tp * rows * HIDDEN_BYTES)
    if sp.cp > 1:  # all GPUs hold all rows; the experts' partial sums are added with one ring all-reduce
        return 2 * (sp.ep - 1) / sp.ep * rows * HIDDEN_BYTES
    if sp.ep > 1:  # one GPU's rows go to the GPUs that own their 6 experts, and come back
        return 2 * rows * (sp.ep - 1) * (1 - (1 - 1 / sp.ep) ** 6) * HIDDEN_BYTES
    return 0.0


DECODE_CONTEXT = 8192  # each user's context in a decode row, tokens


def kv_read(sp: Split, users_on_copy: float, ctx: int) -> float:
    """KV-cache bytes one GPU reads in a decode step, from the planner's attention model (arc/planner/model.py, lane A's
    measured V4.1 cache layout: 1,584 B per context token over the compressed and indexed rows, every layer's 128-token
    window of 528-B rows): each user's cache once; under CP the context is split over the group; under TP it is
    replicated (one KV head), so every TP GPU reads it all."""
    from arc.planner import model as PM
    a = PM.from_fixture("DeepSeek-V4.1-Flash").attention
    return users_on_copy * (a.read_bytes_per_token * ctx / max(1, sp.cp) + a.read_fixed_per_seq)


def decode(sp: Split, m: Model, hw: dict, users: int) -> dict:
    copies = sp.attn_dp * sp.replicas
    u = math.ceil(users / copies)  # the busiest copy
    rows, drafts = (K + 1) * u, K * u
    total = (K + 1) * users
    ep_users = users / sp.replicas if sp.replicas > 1 else users  # the experts a copy's GPU group serves
    picks_v, picks_d = (K + 1) * ep_users * 6, K * ep_users * 3
    dense = (sum(m.dense_full) + m.dense_mtp + m.head) / sp.tp
    mem = dense + LAYERS * distinct(picks_v, 384) * m.expert_bytes / sp.ep + 3 * distinct(picks_d, 128) * m.mtp_expert_bytes / sp.ep
    kv = kv_read(sp, u, DECODE_CONTEXT)
    mem += kv
    f = m.flops_per_row()
    n_rows = rows / sp.tp  # attention matmuls of a row are shared by tp GPUs
    n_total = total / sp.replicas / sp.ep  # expert work, spread over the EP group
    drafts_total = K * ep_users
    fp8 = LAYERS * (n_rows * (f["attn"] + f["shared"]) + n_total * f["experts"]) + 3 * (drafts / sp.tp * (f["attn"] + f["shared"])) \
        + 3 * drafts_total / sp.ep * (2 * 3 * m.expert_params)
    head = rows / sp.tp * f["head"]
    net = LAYERS * _net(sp, rows, "v") + 3 * _net(sp, drafts, "d")
    return _finish(hw, mem, fp8, head, net, {"users": users, "context": DECODE_CONTEXT, "kv_GB": round(kv / 1e9, 4),
                                             "users_on_busiest_copy": u, "verify_rows_per_gpu_attention": rows, "draft_rows": drafts,
                                             "distinct_experts_per_layer_expected": round(distinct(picks_v, 384), 1), "split": f"tp={sp.tp} cp={sp.cp} attn_dp={sp.attn_dp} ep={sp.ep} replicas={sp.replicas}"})


def prefill(sp: Split, m: Model, hw: dict, tokens: int) -> dict:
    steps = math.ceil(tokens / sp.chunk)
    per_copy = tokens / sp.replicas if sp.replicas > 1 else tokens
    rows = per_copy / sp.cp if sp.cp > 1 and sp.tp == 1 else per_copy  # CP shares rows; TP shares each row's matrices
    share = 1 / sp.tp  # of every attention matmul
    chunk = min(sp.chunk, per_copy)
    n_e = distinct(chunk * 6, 384)
    dense_a = sum(m.dense_full[:FULL_LAYERS]) * share
    tail = (sum(m.dense_full[FULL_LAYERS:]) + m.head) * share
    experts = FULL_LAYERS * n_e * m.expert_bytes / sp.ep
    tail_e = (LAYERS - FULL_LAYERS) * distinct(TAIL_ROWS * 6, 384) * m.expert_bytes / sp.ep
    mem = steps * (dense_a + experts) + tail + tail_e
    from arc.planner import model as PM
    a = PM.from_fixture("DeepSeek-V4.1-Flash").attention
    kv = sum(a.read_bytes_per_token * (k * chunk) / max(1, sp.cp) + a.read_fixed_per_seq for k in range(steps))
    mem += kv  # each chunk reads the cache of the tokens before it
    f = m.flops_per_row()
    fp8 = FULL_LAYERS * (rows * share * (f["attn"] + f["shared"]) + per_copy * f["experts"] / sp.ep) \
        + (LAYERS - FULL_LAYERS) * TAIL_ROWS * ((f["attn"] + f["shared"]) * share / (sp.cp if sp.cp > 1 else 1) + f["experts"] / sp.ep)
    if sp.cp > 1:  # the partial sums of every row (MoE all-reduce) and the cache-bound values gathered over the CP group
        net = FULL_LAYERS * (2 * (sp.ep - 1) / sp.ep + (sp.cp - 1) / sp.cp) * per_copy * HIDDEN_BYTES
    else:
        net = FULL_LAYERS * (_net(sp, per_copy, "p"))
    return _finish(hw, mem, fp8, 0.0, net, {"tokens": tokens, "chunk": sp.chunk, "chunk_steps": steps, "kv_GB": round(kv / 1e9, 4),
                                            "prompt_rows_per_gpu": round(rows), "distinct_experts_per_layer_expected": round(n_e, 1),
                                            "split": f"tp={sp.tp} cp={sp.cp} attn_dp={sp.attn_dp} ep={sp.ep} replicas={sp.replicas}"})


FORMULAS = {"memory": "bytes one GPU must read (dense weights / tp + expected different experts x size / ep + the KV cache it attends over) / HBM read bandwidth (hbm_read_tbs)",
            "compute": "matrix FLOPs one GPU must do / peak FLOP rate (FP8, plus the vocabulary head at BF16)",
            "network": "bytes one GPU must send per layer x layers / link speed"}


def _finish(hw: dict, mem: float, fp8: float, head: float, net: float, inputs: dict) -> dict:
    comp = None if not _rate(hw, "fp8_tflops") else _ms(fp8, _rate(hw, "fp8_tflops")) + (_ms(head, _rate(hw, "bf16_tflops")) or 0.0)
    vals = {"memory": _ms(mem, _rate(hw, MEMORY_RATE)), "compute": comp, "network": _ms(net, _rate(hw, "alltoall_gbs"))}
    work = {"memory": {"GB_read_per_gpu": round(mem / 1e9, 3)}, "compute": {"FP8_GFLOP_per_gpu": round(fp8 / 1e9, 2), "BF16_GFLOP_per_gpu": round(head / 1e9, 2)},
            "network": {"MB_sent_per_gpu": round(net / 1e6, 2)}}
    known = {k: v for k, v in vals.items() if v is not None}
    best = max(known, key=known.get) if known else None
    return {"bounds_ms": {k: {"value": None if v is None else round(v, 4), "formula": FORMULAS[k], "inputs": {**inputs, **work[k]}, "label": "calculated"} for k, v in vals.items()},
            "bound_ms": None if best is None else round(known[best], 4), "binds": best}


def _key(sp: Split) -> str:
    return sp.name.split(" (")[0]


def rows(hw: dict, m: Model, measured: list[dict]) -> list[dict]:
    """One row per layout, phase and size, with what was measured next to the bound."""
    out = []
    for sp in SPLITS:
        for phase, sizes, fn in (("decode", DECODE_USERS, decode), ("prefill", PREFILL_TOKENS, prefill)):
            for size in sizes:
                key = {"users": size} if phase == "decode" else {"tokens": size}
                rid = f"{_key(sp)}/{phase}/{size}"
                b = fn(sp, m, hw, size)
                own = [x for x in measured if x["layout"] == _key(sp) and x["phase"] == phase and x["size"] == size]
                best = min(own, key=lambda x: x["ms"]) if own else None
                mm = {"value": None, "label": "not measured", "mode": None, "commit": None, "source": None} if best is None else \
                    {"value": best["ms"], "label": "measured", "mode": best["mode"], "commit": best["commit"], "source": best["source"]}
                out.append({"id": rid, "layout": sp.name, "split": {"tp": sp.tp, "attn_dp": sp.attn_dp, "cp": sp.cp, "ep": sp.ep, "replicas": sp.replicas, "chunk": sp.chunk},
                            "runs_today": {"can": sp.can, "why": sp.why, "where": sp.where}, "phase": phase, **key, "draft_k": K if phase == "decode" else None,
                            **b, "measured_ms": mm, "measured_all": own,
                            "gap_x": None if best is None or not b["bound_ms"] else round(best["ms"] / b["bound_ms"], 2)})
    return out


def rankings(rs: list[dict]) -> list[dict]:
    """Per phase and size: the order by bound, the order by measurement, and the pairs where they disagree."""
    out = []
    for phase, sizes in (("decode", DECODE_USERS), ("prefill", PREFILL_TOKENS)):
        for size in sizes:
            g = [r for r in rs if r["phase"] == phase and (r.get("users") == size or r.get("tokens") == size)]
            by_bound = [r["id"] for r in sorted(g, key=lambda r: r["bound_ms"])]
            meas = [r for r in g if r["measured_ms"]["value"] is not None]
            by_meas = [r["id"] for r in sorted(meas, key=lambda r: r["measured_ms"]["value"])]
            dis = []
            for i, a in enumerate(meas):
                for b in meas[i + 1:]:
                    sb, sm = a["bound_ms"] - b["bound_ms"], a["measured_ms"]["value"] - b["measured_ms"]["value"]
                    if sb * sm < 0 or (sb == 0 and sm != 0):
                        dis.append({"pair": [a["id"], b["id"]], "bound_says": f"{a['id']} {'faster' if sb < 0 else 'not slower'}" if sb != 0 else "the same", "measured_says": f"{a['id'] if sm < 0 else b['id']} is faster"})
            out.append({"phase": phase, "size": size, "by_bound": by_bound, "by_measured": by_meas, "disagreements": dis})
    return out


def build(hw: dict | None = None, measured: list[dict] | None = None, now: str | None = None) -> dict:
    hw = hw or hardware()
    m = Model()
    if measured is None:
        measured = json.loads((FIX / "roofline_measured.json").read_text())["rows"]
    rs = rows(hw, m, measured)
    below = [r["id"] for r in rs if r["phase"] == "decode" and r["bound_ms"] < QUESTION_MS]
    return {"schema": SCHEMA, "generated": now or _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or None,
            "model": {"name": MODEL, "revision": m.file["revision"], "config": f"~/.cache/huggingface/.../{m.file['revision']}/config.json",
                      "weights": m.file["source"]},
            "hardware": {"gpu": GPU, "count": COUNT, "quantities": hw, "note": ("no H200 hardware measurement is stored; every value below is the datasheet's, which is an upper limit, so the bounds are lower limits"
                                                                               if not any(q["label"] == "measured" for q in hw.values()) else "measured values come from the knowledge base")},
            "assumptions": ASSUMPTIONS, "rows": rs, "rankings": rankings(rs),
            "target": {"step_ms": TARGET_MS, "question_ms": QUESTION_MS, "rows_that_can_be_below_by_bound": below,
                       "note": "by bound only: a bound says what can't be beaten, not what will be reached"},
            "sources": {"bounds": "arc/planner/roofline.py (calculated)", "measured": "arc/planner/fixtures/roofline_measured.json (each row names its file)",
                        "weights": "arc/planner/fixtures/deepseek_v41_weights.json, from runs/dsv41-h200/artifacts/lane_a/tensors.json"}}


# ---- text -------------------------------------------------------------------------------------------------------------

def _ms_txt(v: float | None) -> str:
    return "-" if v is None else (f"{v:,.2f} ms" if v < 10 else f"{v:,.1f} ms" if v < 1000 else f"{v / 1000:,.2f} s")


def markdown(d: dict) -> str:
    L = ["# Roofline: DeepSeek-V4.1-Flash on 4x H200", "",
         "Lower bounds for every layout, next to what was measured. Built by `arc/planner/roofline.py`; data in "
         "`runs/dsv41-h200/analysis/roofline.json`.", "",
         f"**Hardware.** {d['hardware']['note']}.", "", "| quantity | value | label | source |", "| --- | --- | --- | --- |"]
    for q, e in d["hardware"]["quantities"].items():
        L.append(f"| {q} | {'not known' if e['value'] is None else str(e['value']) + ' ' + e['unit']} | {e['label']} | {e['source']} |")
    L += ["", "**How to read a bound.** The step can't be faster than the largest of three limits: reading the weights (memory), doing the "
              "arithmetic (compute) and moving data between GPUs (network). A bound is calculated, never measured. Work that is not counted can only make "
              "the real step slower.", "",
          "## Decode step, 5 drafts", "", "| layout | runs today | users | memory | compute | network | bound (which) | measured | gap |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in d["rows"]:
        if r["phase"] != "decode":
            continue
        b = r["bounds_ms"]
        L.append(f"| {r['layout']} | {'yes' if r['runs_today']['can'] else 'no'} | {r['users']} | {_ms_txt(b['memory']['value'])} | {_ms_txt(b['compute']['value'])} | {_ms_txt(b['network']['value'])} | "
                 f"{_ms_txt(r['bound_ms'])} ({r['binds']}) | {_ms_txt(r['measured_ms']['value']) if r['measured_ms']['value'] else 'not measured'} | {'-' if r['gap_x'] is None else str(r['gap_x']) + 'x'} |")
    L += ["", "## One prompt, read alone", "", "| layout | runs today | tokens | memory | compute | network | bound (which) | measured | gap |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in d["rows"]:
        if r["phase"] != "prefill":
            continue
        b = r["bounds_ms"]
        L.append(f"| {r['layout']} | {'yes' if r['runs_today']['can'] else 'no'} | {r['tokens']:,} | {_ms_txt(b['memory']['value'])} | {_ms_txt(b['compute']['value'])} | {_ms_txt(b['network']['value'])} | "
                 f"{_ms_txt(r['bound_ms'])} ({r['binds']}) | {_ms_txt(r['measured_ms']['value']) if r['measured_ms']['value'] else 'not measured'} | {'-' if r['gap_x'] is None else str(r['gap_x']) + 'x'} |")
    L += ["", "## Where the bound order and the measured order disagree", ""]
    any_dis = False
    for x in d["rankings"]:
        for z in x["disagreements"]:
            any_dis = True
            L.append(f"- {x['phase']}, size {x['size']:,}: the bound says {z['bound_says']}; the measurement says {z['measured_says']} ({' vs '.join(z['pair'])}).")
    if not any_dis:
        L.append("Nowhere, among layouts with both a bound and a measurement at the same size.")
    L += ["", "## Can a 13.8 ms step go below 6 ms?", "",
          f"Decode rows whose bound is below {d['target']['question_ms']} ms, so nothing here rules it out:", ""]
    L += [f"- {i}" for i in d["target"]["rows_that_can_be_below_by_bound"]] or ["- none"]
    L += ["", "## Assumptions", ""] + [f"- {a}" for a in d["assumptions"]]
    L += ["", "## What is not measured", "", "Any row marked 'not measured' has no record. The rows with a measurement name their file in the JSON (`measured_ms.source`)."]
    return "\n".join(L) + "\n"


def main() -> int:
    d = build()
    out = ROOT / "runs" / "dsv41-h200" / "analysis" / "roofline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=1))
    (ROOT / "docs" / "roofline.md").write_text(markdown(d))
    print(f"{len(d['rows'])} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
