"""Time accounting table from a timeline run (CPU only): phase, measured, floor, gap, owner.

  python -m infra.h200.time_table <local dir with timeline_rank*.json> [--md]

Per DP rank and config (total concurrency x context): the decode step's wall time (overlap on), its GPU span/busy
time and kernel classes (profiled steps, overlap off), DSpark phase events, driver votes, and the floors from
infra/h200/floors.py. Phases map kernel classes to the levers that own them.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from floors import floors  # noqa: E402

PHASES = (  # phase, kernel classes, owner
    ("routed experts (MoE GEMMs)", ("moe_grouped_gemm",), "K (K4)"),
    ("EP dispatch/combine + all-reduce", ("ep_comm",), "M"),
    ("dense FP8 GEMMs", ("fp8_gemm_tilelang",), "K (K3)"),
    ("BF16/FP32 GEMMs (heads, wo_a, gate, HC)", ("bf16_fp32_gemm",), "K (K3) / M"),
    ("activation quant", ("act_quant",), "K / M (fusion)"),
    ("sparse attention", ("attention_flashmla",), "K (K1)"),
    ("KV gather/unpack stand-in", ("kv_gather_unpack",), "K (K1)"),
    ("indexer logits", ("indexer_logits",), "K (K2)"),
    ("top-k select", ("topk_select",), "K (K2)"),
    ("KV/meta/compressor glue", ("tilelang_kv_meta",), "M"),
    ("HC prenorm/sinkhorn/post", ("hc_prenorm_sinkhorn_post",), "M"),
    ("RMSNorm", ("rmsnorm",), "M"),
    ("Engram", ("engram",), "M"),
    ("sampling/scoring", ("sampling_scoring",), "M"),
    ("elementwise/misc torch", ("torch_elementwise_misc", "other"), "M"),
    ("memcpy/memset", ("memcpy_memset",), "M"),
    ("observability: expert counter index_add (diagnostic runs only)", ("observe_expert_counter",), "-"),
)


def load(run_dir: str) -> dict[int, list[dict]]:
    out = {}
    for path in glob.glob(f"{run_dir}/timeline_rank*.json"):
        out[int(Path(path).stem.removeprefix("timeline_rank"))] = json.load(open(path))
    return out


def table(run_dir: str) -> list[dict]:
    ranks = load(run_dir)
    rows = []
    configs = {(r["conc"], r["context"]) for recs in ranks.values() for r in recs}
    for conc, ctx in sorted(configs):
        recs = {rank: next(r for r in recs if (r["conc"], r["context"]) == (conc, ctx)) for rank, recs in ranks.items()
                if any((r["conc"], r["context"]) == (conc, ctx) for r in recs)}
        busiest = max(recs.values(), key=lambda r: r["decode_overlap"]["wall_ms_per_step"])
        k = busiest.get("decode_kernels") or {}
        by = k.get("by_class_ms_per_step") or {}
        tpb = busiest["decode_overlap"].get("tokens_per_block") or 1.0
        fl = floors(conc, ctx, 5, tpb)
        fl["step_ms"] = fl["floor_ms"]["total_bandwidth"]
        fl["experts_ms"] = fl["floor_ms"]["experts"]
        fl["dense_ms"] = fl["floor_ms"]["dense"]
        wall = busiest["decode_overlap"]["wall_ms_per_step"]
        sync = busiest["decode_sync"]["wall_ms_per_step"]
        span, busy = k.get("span_ms", 0) / max(k.get("steps", 1), 1), k.get("busy_ms", 0) / max(k.get("steps", 1), 1)
        phases = []
        for name, classes, owner in PHASES:
            ms = sum((by.get(c) or [0, 0])[1] for c in classes)
            n = sum((by.get(c) or [0, 0])[0] for c in classes)
            phases.append({"phase": name, "ms": round(ms, 3), "kernels": n, "owner": owner})
        votes = busiest["decode_overlap"].get("votes") or {}
        rows.append({
            "conc": conc, "context": ctx, "rank": busiest["rank"], "per_rank": busiest["per_rank"],
            "tokens_per_block": tpb, "wall_overlap_ms": wall, "wall_sync_ms": sync,
            "gpu_span_ms": round(span, 3), "gpu_busy_ms": round(busy, 3), "launch_gaps_ms": round(span - busy, 3),
            "host_outside_gpu_ms": round(sync - span, 3), "kernels_per_step": k.get("kernels_per_step"),
            "dspark_phases_ms": busiest["decode_sync"].get("phases_ms_mean"),
            "votes_ms_per_step": {op: round(v[1] / max(busiest["decode_overlap"]["steps"], 1), 3)
                                  for op, v in votes.items()},
            "floor": fl, "phases": phases,
            "tok_s_user": round(tpb / wall * 1e3, 1), "floor_tok_s_user": round(tpb / fl["step_ms"] * 1e3, 1),
            "prefill_chunk": busiest.get("prefill_chunk") or next((r.get("prefill_chunk") for r in recs.values()
                                                                    if r.get("prefill_chunk")), None),
            "prefill_step_wall_ms_mean": busiest.get("prefill_step_wall_ms_mean"),
        })
    return rows


def markdown(rows: list[dict]) -> str:
    out = []
    for r in rows:
        fl = r["floor"]
        out.append(f"### c{r['conc']} x {r['context']:,} (busiest rank {r['rank']}, {r['per_rank']} req/rank, "
                   f"{r['tokens_per_block']:.2f} tok/block)\n")
        out.append("| phase | measured ms/step | floor ms/step | gap ms | owner |\n| --- | --- | --- | --- | --- |")
        out.append(f"| **step (overlap on)** | {r['wall_overlap_ms']:.2f} | {fl['step_ms']:.2f} | "
                   f"{r['wall_overlap_ms'] - fl['step_ms']:.2f} | all |")
        out.append(f"| step (overlap off) | {r['wall_sync_ms']:.2f} | | | |")
        out.append(f"| GPU busy (kernels) | {r['gpu_busy_ms']:.2f} | {fl['step_ms']:.2f} | "
                   f"{r['gpu_busy_ms'] - fl['step_ms']:.2f} | K/M |")
        out.append(f"| launch/dependency gaps inside the GPU span | {r['launch_gaps_ms']:.2f} | 0 | "
                   f"{r['launch_gaps_ms']:.2f} | M |")
        out.append(f"| host outside the GPU span (sync step) | {r['host_outside_gpu_ms']:.2f} | 0 | "
                   f"{r['host_outside_gpu_ms']:.2f} | M / A |")
        for p in r["phases"]:
            if p["ms"] > 0.005:
                floor = {"routed experts (MoE GEMMs)": fl.get("experts_ms"),
                         "dense FP8 GEMMs": fl.get("dense_ms")}.get(p["phase"], "")
                floor_s = f"{floor:.2f}" if isinstance(floor, (int, float)) else ""
                gap = f"{p['ms'] - floor:.2f}" if isinstance(floor, (int, float)) else ""
                out.append(f"| {p['phase']} ({p['kernels']:.0f} kernels) | {p['ms']:.3f} | {floor_s} | {gap} | "
                           f"{p['owner']} |")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    rows = table(sys.argv[1])
    print(markdown(rows) if "--md" in sys.argv else json.dumps(rows, indent=1))
