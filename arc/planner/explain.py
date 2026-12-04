"""Plain-English reasons for a recommended layout: which resource binds each phase, and why this split.

Every sentence is computed from the cost model's own numbers at the recommended operating point.
"""
from __future__ import annotations

from arc.planner import cost
from arc.planner.config import Config
from arc.planner.hardware import Accelerator
from arc.planner.model import ModelSpec
from arc.planner.workload import Workload


def _pct(part: float, total: float) -> str:
    return f"{100 * part / total:.0f}%" if total else "-"


def why(m: ModelSpec, hw: Accelerator, cfg: Config, p: cost.Point, mem: cost.Memory, w: Workload, c: cost.Coeffs,
        role: str, engine: str = "vllm") -> list[str]:
    s = p.step
    out = []
    head = {"best latency": "Highest interactivity of any layout that meets the TTFT bound",
            "best throughput": "Most tokens per GPU while meeting the SLO",
            "best cost": "Lowest $ per million output tokens while meeting the SLO",
            "default for the SLO": "The default: most tokens per GPU at an interactivity well inside the SLO",
            "candidate": "At its best point inside the SLO"}[role]
    out.append(f"{head}: {p.tput_per_gpu:,.0f} tok/s/GPU at {p.intvty_p90:.0f} tok/s/user p90 (concurrency {p.conc}), "
               f"p90 TTFT {p.ttft_p90_s:.2f} s, ${p.usd_per_mtok_out:.2f} per million output tokens "
               f"(${p.usd_per_mtok:.3f} per million tokens counting cached input) on {cfg.gpus}x {hw.name} "
               f"with {engine}.")
    out.append(f"Memory: {mem.why}" + (f"; host-resident tables ({m.host_bytes / 1e9:.0f} GB) live in host DRAM "
                                       f"because HBM cannot also hold them" if cfg.host_tables else "") + ".")
    parts = {"weight reads": s.weights_ms, "KV reads": s.kv_ms, "compute": s.compute_ms,
             "communication": s.comm_ms, "fixed overhead": s.overhead_ms}
    detail = ", ".join(f"{k} {v:.2f} ms" for k, v in parts.items() if v > 0.005)
    out.append(f"Decode is bound by {s.binding} ({_pct(parts.get(s.binding, 0), s.total_ms)} of a {s.total_ms:.2f} ms "
               f"step; {detail}). With {p.batch:.0f} sequences decoding per engine"
               + (f" and {m.drafter.draft_tokens + 1} verified tokens each ({m.drafter.method}, acceptance "
                  f"{m.drafter.acceptance})" if m.drafter else "") + f", that is {p.tpot_ms:.2f} ms per output token.")
    if m.moe:
        verify = (m.drafter.draft_tokens + 1) if m.drafter else 1
        touched = cost.touched_experts(m, max(1.0, p.batch) * verify)
        out.append(f"Each step touches about {touched:.0f} of {m.moe.experts} experts per layer; "
                   + (f"expert parallelism over {cfg.decode.ep} GPUs gives each GPU 1/{cfg.decode.ep} of them to stream, "
                      f"and the all-to-all costs {s.comm_ms:.2f} ms per step." if cfg.decode.ep > 1 else
                      f"every GPU streams its 1/{cfg.decode.tp} shard of each touched expert (no all-to-all)."
                      if cfg.decode.tp > 1 else "one GPU streams them all."))
    if cfg.decode.dp_attention and m.attention.replicated_under_tp:
        out.append(f"Attention is data-parallel: {m.name.split('/')[-1]} has one KV head, so tensor parallelism would "
                   f"replicate every sequence's KV {cfg.decode.tp} times; DP keeps each sequence on one GPU.")
    elif cfg.decode.tp > 1 and not cfg.decode.dp_attention:
        out.append(f"Attention and dense layers are tensor-parallel over {cfg.decode.tp} GPUs"
                   + (" (KV is replicated on each: one KV head)" if m.attention.replicated_under_tp else "") + ".")
    if cfg.prefill:
        out.append(f"Prefill runs on its own {cfg.prefill.gpus} GPUs ({cfg.prefill.label()}), so decode never waits for "
                   f"it; the prefill side is {100 * p.prefill_busy:.0f}% busy at this load.")
    else:
        out.append(f"Prefill shares the decode GPUs: it takes {100 * p.prefill_busy:.0f}% of their time at this load"
                   + (" (cheap here, because the prefix cache serves most of each request)" if p.prefill_busy < 0.2
                      else "; disaggregating it would protect decode") + ".")
    if cfg.afd:
        out.append(f"Attention-FFN disaggregation: {cfg.afd.attn_gpus} GPUs run attention and hold KV, "
                   f"{cfg.afd.ffn_gpus} run experts, so expert reads are shared by every attention GPU's batch.")
    if cfg.host_kv:
        out.append("A host-DRAM KV tier holds idle sessions' prefixes; each turn reloads its prefix over the host link "
                   f"({hw.host_link_gbs:.0f} GB/s per GPU) instead of re-prefilling it.")
    if p.note:
        out.append(f"Caveat: {p.note}.")
    return out


_RESOURCE = {"weight reads": "HBM bandwidth (weights)", "KV reads": "HBM bandwidth (KV cache)",
             "compute": "Tensor compute", "communication": "NVLink", "fixed overhead": "Per-step overhead (launch, "
                                                                                       "scheduling, sampling)"}


def binding(m: ModelSpec, hw: Accelerator, cfg: Config, p: cost.Point) -> list[dict]:
    """Which resource binds each phase at this point, with that resource's share of the phase."""
    s = p.step
    parts = {"weight reads": s.weights_ms, "KV reads": s.kv_ms, "compute": s.compute_ms,
             "communication": s.comm_ms, "fixed overhead": s.overhead_ms}
    top = max((k for k in parts if k != "communication"), key=parts.get)
    out = [{"phase": "decode", "resource": _RESOURCE[top], "share": round(parts[top] / s.total_ms, 3) if s.total_ms else 0,
            "detail": f"{parts[top]:.2f} ms of a {s.total_ms:.2f} ms decode step at concurrency {p.conc} "
                      f"(" + ", ".join(f"{k} {v:.2f} ms" for k, v in parts.items() if v > 0.005) + ")"}]
    span = cfg.decode.tp if not cfg.afd else cfg.afd.attn_gpus + cfg.afd.ffn_gpus
    out.append({"phase": "communication", "resource": "NVLink" if span <= hw.domain else "scale-out network",
                "share": round(s.comm_ms / s.total_ms, 3) if s.total_ms else 0,
                "detail": ("all-to-all for expert dispatch and combine" if cfg.decode.ep > 1 or cfg.afd else
                           "all-reduce after attention and MLP (tensor parallel)" if cfg.decode.tp > 1 else
                           "none: one GPU per engine") + f", {s.comm_ms:.2f} ms per step"})
    out.append({"phase": "prefill", "resource": "Tensor compute", "share": round(p.prefill_busy, 3),
                "detail": (f"the prefill pool is {100 * p.prefill_busy:.0f}% busy" if cfg.prefill else
                           f"prefill takes {100 * p.prefill_busy:.0f}% of the decode GPUs' time")
                          + (" and requests queue for it" if p.prefill_busy >= 0.9 else "")})
    return out


def tradeoffs(m: ModelSpec, hw: Accelerator, cfg: Config, p: cost.Point, engine: str, extrapolated: str | None) -> list:
    """What this layout gives up, in plain words."""
    out = []
    if cfg.decode.dp_attention:
        out.append("Data-parallel attention: each user's attention runs on one GPU, so single-user speed is below a "
                   "tensor-parallel layout's.")
    elif cfg.decode.tp > 1 and m.attention.replicated_under_tp:
        out.append(f"Tensor-parallel attention replicates each sequence's KV {cfg.decode.tp} times (one KV head), so "
                   f"far fewer sessions fit.")
    if cfg.prefill:
        out.append(f"Two pools to run ({cfg.prefill.gpus} prefill : {cfg.gpus - cfg.prefill.gpus} decode); each "
                   f"prompt's KV moves between them, and the ratio suits this load (longer prompts need more prefill).")
    if cfg.afd:
        out.append("Attention-FFN disaggregation has no measured deployment for this model: the prediction is the "
                   "cost model's alone.")
    if cfg.host_kv:
        out.append(f"Host-DRAM KV tier: a returning session reloads its prefix over the host link "
                   f"({hw.host_link_gbs:.0f} GB/s per GPU), which adds to its TTFT.")
    if cfg.host_tables:
        out.append(f"Host-resident tables ({m.host_bytes / 1e9:.0f} GB): every step's lookups cross the host link.")
    out.append(f"{cfg.gpus} GPUs at ${hw.usd_per_h:.2f}/GPU-hour is ${cfg.gpus * hw.usd_per_h:,.2f}/hour "
               f"({hw.price_source}).")
    out.append(f"Predicted with {engine}'s fitted efficiency; the engines differ by up to 2x in per-step overhead.")
    if extrapolated:
        out.append(f"Outside the calibration data: {extrapolated}.")
    return out
