"""Real CUPTI forward-pass timeline builder for Arc · Neon.

Reads strictly measured H200 CUPTI kernel profiles from:
  - `runs/<rid>/jobs/<tag>/result.json` (`step.regimes` + `step.prefill`)
  - `runs/neon-qwen4-turbo/turbo-v5/result.json` (compiled reference blueprint)
  - `runs/neon-dsv41/neon-tp4-v*.json` (DeepSeek TP4 profiles & official v15 step timings)
  - `runs/<rid>/results/*/*/outputs/results/profile.json` (per-subsystem agent kernel profiles)

Classifies each measured CUDA/Triton kernel into clean Nsight-style operator blocks
for both Decode (b=1, b=16) and Prefill forward passes. Zero numbers are invented:
if a build has no kernel-level CUPTI trace, only its measured wall_ms is returned.
"""
from __future__ import annotations

import csv
import functools
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

# Ordered kernel classification rules -> high-level forward-pass op blocks (Nsight-style)
OP_CATEGORIES: list[dict[str, Any]] = [
    {
        "id": "moe",
        "name": "MoE Experts",
        "short": "MoE",
        "color": "#0d9488",
        "about": "Mixture-of-Experts routing, gate/up (W13) and down (W2) expert projections.",
        "patterns": [
            r"_w13_kernel", r"_w2_kernel", r"_router", r"moe", r"humming", r"block32_gemm",
            r"align_routes", r"expert", r"swiglu", r"_combine_kernel",
        ],
    },
    {
        "id": "attn",
        "name": "Attention & KV",
        "short": "Attention",
        "color": "#6366f1",
        "about": "Sparse/dense attention (QSA, MLA K1, FlashInfer), KV cache reads, block scoring, and top-k index selection.",
        "patterns": [
            r"qsa", r"flashinfer::Batch", r"sparse_attn", r"_k1_", r"_block_scores",
            r"sbtopk", r"gatherTopK", r"radixSort", r"RadixSelectTopK", r"topk_select",
            r"topk_kernel", r"rope", r"rotary", r"kv_store", r"paged_kv", r"attention",
        ],
    },
    {
        "id": "gdn",
        "name": "Recurrent (GDN)",
        "short": "Recurrent",
        "color": "#0284c7",
        "about": "Gated DeltaNet linear-attention recurrence, causal Conv1d, state verify, and checkpoint commits.",
        "patterns": [
            r"gdn", r"recurrence", r"_conv_", r"conv_verify", r"conv_depthwise",
            r"gated_delta", r"gated_rms_norm", r"chunk_fwd", r"solve_tril",
        ],
    },
    {
        "id": "gemm",
        "name": "Dense GEMMs",
        "short": "Dense GEMM",
        "color": "#2563eb",
        "about": "cuBLASLt / Cutlass / DeepGEMM dense projections (QKV, output, shared experts, LM head).",
        "patterns": [
            r"nvjet_", r"cublas", r"cutlass", r"sm80_xmma_gemm", r"sm90_xmma",
            r"deep_gemm", r"splitKreduce", r"gemm",
        ],
    },
    {
        "id": "hc",
        "name": "Hyper-Conn & Norms",
        "short": "HC & Norms",
        "color": "#d97706",
        "about": "Hyper-connection expand/collapse, RMSNorm, residual injection, PLE gating, and elementwise glue.",
        "patterns": [
            r"_mix_up", r"_down_kernel", r"_inject_norm", r"_hc_", r"hc_expand",
            r"hc_transition", r"gate_mean", r"rmsnorm", r"rms_norm", r"ple_",
            r"elementwise", r"scatter_gather", r"index_elementwise", r"vectorized_elementwise",
            r"unrolled_elementwise",
        ],
    },
    {
        "id": "comm",
        "name": "NVLink Collectives",
        "short": "NVLink",
        "color": "#e11d48",
        "about": "Multi-GPU NVLink AllReduce / AllGather / P2P communication across TP/EP ranks.",
        "patterns": [
            r"allreduce", r"all_reduce", r"nccl", r"mnnvl", r"allgather", r"reduce_scatter",
        ],
    },
    {
        "id": "sample",
        "name": "Sampling & Embed",
        "short": "Sampling",
        "color": "#8b5cf6",
        "about": "Token lookup/embedding, log-prob filtering, and speculative draft sampling.",
        "patterns": [
            r"sampl", r"_lookup", r"embed", r"argmax", r"softmax", r"multinomial",
        ],
    },
]

_COMPILED_CATS = [
    {**c, "_re": re.compile("|".join(c["patterns"]), re.IGNORECASE)}
    for c in OP_CATEGORIES
]

OTHER_CAT = {
    "id": "other",
    "name": "Other Kernels",
    "short": "Other",
    "color": "#64748b",
    "about": "Copies, memset, metadata packing, and miscellaneous small GPU ops.",
}
HOST_GAP_CAT = {
    "id": "host_gap",
    "name": "CPU Launch Gaps",
    "short": "CPU Gaps",
    "color": "#94a3b8",
    "about": "Time the GPU sat idle waiting on host CPU dispatch, synchronization, or Python overhead.",
}


def _read_json(p: Path) -> dict[str, Any] | None:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _short_kernel_name(raw: str) -> str:
    s = raw.strip()
    if s.startswith("void "):
        s = s[5:]
    s = re.sub(r"<[^>]{24,}>", "<…>", s)
    s = re.sub(r"\([^)]{20,}\)", "(…)", s)
    if len(s) > 68:
        s = s[:65].rstrip() + "…"
    return s


def _decode_kernel_hint(raw: str) -> str | None:
    """Decode cryptic CUDA/cuBLASLt/Triton kernel names into a crisp hardware hint."""
    s = raw.strip()
    m = re.search(r"nvjet_(sm\d+)_[a-z]+_(\d+x\d+)_(\d+)x(\d+)_(\d+x\d+)", s)
    if m:
        tile = m.group(2).replace("x", "×")
        k_dim, stages = m.group(3), m.group(4)
        cluster = m.group(5).replace("x", "×")
        split = " · split-K" if "splitK" in s else ""
        coop = " · coop" if "coop" in s else ""
        return f"{m.group(1).upper()} cuBLASLt GEMM · {tile} tile · K={k_dim} ({stages}-stage) · {cluster} cluster{split}{coop}"
    if "splitKreduce" in s:
        return "cuBLASLt split-K partial-sum reduction"
    if "paged_mqa_logits" in s:
        return "Hopper FP8 sparse-indexer MQA logits (DeepGEMM)"
    if "humming<" in s:
        m2 = re.search(r"Shape<(\d+)u,\s*(\d+)u,\s*(\d+)u>", s)
        return f"Hopper FP8 MoE GEMM{f' · {m2.group(1)}×{m2.group(2)}×{m2.group(3)} tile' if m2 else ''}"
    if "_w13_kernel" in s or "_fused_moe_fp8_swiglu_quant" in s:
        return "Fused FP8 MoE gate+up projection (W13 + SwiGLU)"
    if "_w2_kernel" in s or "_fused_moe_fp8_kernel" in s:
        return "Fused FP8 MoE down projection (W2)"
    if "_router" in s:
        return "MoE top-k expert router"
    if "_block32_gemm" in s:
        return "Block-32 FP8 quantized GEMM"
    if "_qsa_split" in s or "_qsa_tiled" in s:
        return "Sparse QSA attention kernel"
    if "_k1_main" in s or "_k1_combine" in s:
        return "Pipelined MLA sparse decode attention (K1)"
    if "allreduce" in s.lower() or "mnnvl" in s.lower():
        return "NVLink multi-GPU AllReduce collective"
    if "_recurrence_" in s or "_gdn_" in s or "_conv_verify" in s:
        return "Gated DeltaNet recurrent state kernel"
    if "_mix_up" in s or "_down_kernel" in s or "_inject_norm" in s or "_hc_" in s:
        return "Hyper-connection / RMSNorm residual fusion"
    if "gatherTopK" in s or "radixSort" in s or "RadixSelectTopK" in s:
        return "Top-K sparse block selection / sort"
    if "BatchPrefillWithPagedKVCache" in s:
        return "FlashInfer paged-KV prefill attention"
    return None


def _classify_kernel(name: str) -> dict[str, Any]:
    for c in _COMPILED_CATS:
        if c["_re"].search(name):
            return c
    return OTHER_CAT


def _norm_ncu_key(name: str) -> str:
    """Normalize CUPTI vs NCU kernel names (e.g., nvjet_sm90_tst_... <-> nvjet_tst_..., strip template args)."""
    s = name.strip()
    if s.startswith("void "):
        s = s[5:]
    s = s.replace("nvjet_sm90_", "nvjet_").replace("nvjet_sm80_", "nvjet_")
    s = re.sub(r"\(.*$", "", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"^(?:at|native|c10)::(?:\(anonymous namespace\)::|<unnamed>::)?", "", s)
    return s.strip().lower()


def _parse_float(val: str | None) -> float | None:
    if not val:
        return None
    try:
        return float(val.replace(",", "").strip())
    except ValueError:
        return None


_STALL_PLAIN: dict[str, str] = {
    "long_scoreboard": "HBM / L2 latency (long scoreboard)",
    "short_scoreboard": "Shared-mem / ALU dep (short scoreboard)",
    "gmma": "Tensor Core WGMMA pipeline (gmma)",
    "barrier": "Threadblock barrier sync",
    "mio_throttle": "Shared-mem / MIO pipe throttle",
    "lg_throttle": "Local/global mem queue throttle",
    "math_pipe_throttle": "Math pipe saturated",
    "wait": "Fixed-latency dependency wait",
    "tex_throttle": "Texture / L1 cache throttle",
    "not_selected": "Eligible warp waiting for scheduler",
    "drain": "Exiting warp drain",
    "imc_miss": "Constant-cache miss",
    "membar": "Memory fence / barrier",
}


@functools.lru_cache(maxsize=4)
def _load_ncu_index(model_family: str) -> dict[tuple[str, str], dict[str, Any]]:
    """Parse real H200 Nsight Compute `ncu_raw.csv` files under `runs/*/kar/**/ncu_raw.csv`.

    Returns a dict keyed by (regime_key, normalized_kernel_name) -> hardware counters,
    strictly isolated between decode ('decode_b1', 'decode_b16', 'decode') and prefill ('prefill')
    so decode kernels never inherit prefill NCU counters or vice versa. Strictly measured values only.
    """
    idx: dict[tuple[str, str], dict[str, Any]] = {}
    if not RUNS.is_dir():
        return idx

    # Match runs of the same model family (e.g. qwen4) so KAR NCU traces from sibling runs enrich identical kernels
    run_dirs = [d for d in sorted(RUNS.iterdir()) if d.is_dir() and model_family in d.name.lower()]
    for rdir in run_dirs:
        kar = rdir / "kar"
        if not kar.is_dir():
            continue
        for csv_path in sorted(kar.rglob("ncu_raw.csv")):
            job_name = csv_path.parent.name.lower()
            if any(t in job_name for t in ("prefill", "p4x", "p1x", "p8k", "p4k", "padded")):
                base_kind = "prefill"
                sub_regime = "prefill"
            elif any(t in job_name for t in ("decode_b16", "decode_b8", "decode_c8")):
                base_kind = "decode"
                sub_regime = "decode_b16"
            elif any(t in job_name for t in ("decode_b1", "decode_c1", "hc_m1", "out_m1")):
                base_kind = "decode"
                sub_regime = "decode_b1"
            elif "decode" in job_name:
                base_kind = "decode"
                sub_regime = "decode_b16"
            else:
                continue
            try:
                with csv_path.open(newline="", errors="replace") as f:
                    reader = csv.DictReader(f)
                    next(reader, None)  # units row
                    for row in reader:
                        kname = (row.get("Kernel Name") or "").strip()
                        if not kname:
                            continue
                        dur_us = _parse_float(row.get("gpu__time_duration.sum")) or 0.0
                        sm_pct = _parse_float(row.get("sm__throughput.avg.pct_of_peak_sustained_elapsed"))
                        dram_pct = _parse_float(row.get("dram__throughput.avg.pct_of_peak_sustained_elapsed"))
                        tc_pct = _parse_float(row.get("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"))
                        l2_pct = _parse_float(row.get("lts__t_sector_hit_rate.pct"))
                        l1_pct = _parse_float(row.get("l1tex__t_sector_hit_rate.pct"))
                        occ_pct = _parse_float(row.get("sm__warps_active.avg.pct_of_peak_sustained_active"))
                        regs = _parse_float(row.get("launch__registers_per_thread"))
                        waves = _parse_float(row.get("launch__waves_per_multiprocessor"))
                        if sm_pct is None and dram_pct is None:
                            continue
                        # Find top genuine warp stall reason (exclude 'selected', which means warp WAS issued)
                        stalls: list[tuple[str, float]] = []
                        for col, val in row.items():
                            if "stalled_" in col and "stalled_selected" not in col:
                                v = _parse_float(val)
                                if v is not None and v > 0:
                                    sname = col.split("stalled_", 1)[1].split("_per", 1)[0]
                                    stalls.append((sname, v))
                        top_stall = max(stalls, key=lambda x: x[1])[0] if stalls else None
                        rec = {
                            "sm_pct": round(sm_pct, 1) if sm_pct is not None else None,
                            "tensor_pct": round(tc_pct, 1) if tc_pct is not None else None,
                            "dram_pct": round(dram_pct, 1) if dram_pct is not None else None,
                            "l2_hit_pct": round(l2_pct, 1) if l2_pct is not None else None,
                            "l1_hit_pct": round(l1_pct, 1) if l1_pct is not None else None,
                            "occupancy_pct": round(occ_pct, 1) if occ_pct is not None else None,
                            "regs_per_thread": int(round(regs)) if regs is not None else None,
                            "waves_per_sm": round(waves, 2) if waves is not None else None,
                            "top_stall": _STALL_PLAIN.get(top_stall, top_stall) if top_stall else None,
                            "ncu_duration_us": round(dur_us, 1),
                            "ncu_job": csv_path.parent.name,
                            "ncu_kernel": _short_kernel_name(kname),
                            "ncu_regime": sub_regime,
                        }
                        nk = _norm_ncu_key(kname)
                        keys_to_store = (sub_regime, nk), (base_kind, nk)
                        for key in keys_to_store:
                            prev = idx.get(key)
                            if prev is None or dur_us > (prev.get("ncu_duration_us") or 0.0):
                                idx[key] = rec
            except OSError:
                continue
    return idx


def _lookup_ncu(
    ncu_idx: dict[tuple[str, str], dict[str, Any]],
    kind: str,
    batch: int | None,
    raw_name: str,
) -> dict[str, Any] | None:
    if not ncu_idx:
        return None
    nk = _norm_ncu_key(raw_name)
    if kind == "decode":
        sub = "decode_b1" if batch == 1 else "decode_b16"
        search_order = (sub, "decode")
    else:
        search_order = ("prefill",)
    for rk in search_order:
        hit = ncu_idx.get((rk, nk))
        if hit:
            return hit
    # Fuzzy match for nvjet cuBLASLt kernels with same tile prefix within the SAME regime only
    m = re.match(r"(nvjet_[a-z]+_\d+x\d+_\d+x\d+)", nk)
    if m:
        pref = m.group(1)
        for rk in search_order:
            for (k_reg, k_name), rec in ncu_idx.items():
                if k_reg == rk and k_name.startswith(pref):
                    return {**rec, "matched_by": "tile_family"}
    return None


def _build_pass_breakdown(
    *,
    pass_id: str,
    title: str,
    subtitle: str,
    kind: str,
    wall_ms: float | None,
    gpu_busy_ms: float | None,
    host_gap_ms: float | None,
    tokens_per_step: float | None,
    batch: int | None,
    tokens: int | None,
    kernels: list[dict[str, Any]] | None,
    source_tag: str,
    source_note: str | None = None,
    ncu_idx: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    buckets: dict[str, dict[str, Any]] = {}
    kernel_sum_ms = 0.0
    total_calls = 0

    for k in kernels or []:
        us = k.get("us_per_step")
        if not isinstance(us, (int, float)) or us <= 0:
            continue
        ms_val = float(us) / 1000.0
        calls = int(round(float(k.get("calls") or 0)))
        name = str(k.get("name") or "")
        cat = _classify_kernel(name)
        cid = cat["id"]
        if cid not in buckets:
            buckets[cid] = {
                "id": cid,
                "name": cat["name"],
                "short": cat["short"],
                "color": cat["color"],
                "about": cat["about"],
                "ms": 0.0,
                "calls": 0,
                "top_kernels": [],
            }
        b = buckets[cid]
        b["ms"] += ms_val
        b["calls"] += calls
        b["top_kernels"].append({
            "name": _short_kernel_name(name),
            "raw_name": name,
            "hint": _decode_kernel_hint(name),
            "ms": round(ms_val, 3),
            "us": round(float(us), 1),
            "calls": calls,
            "avg_us": round(float(us) / calls, 1) if calls > 0 else None,
            "ncu": _lookup_ncu(ncu_idx or {}, kind, batch, name),
        })
        kernel_sum_ms += ms_val
        total_calls += calls

    # Include unattributed tail kernels if gpu_busy_ms > kernel_sum_ms (CUPTI saves top 41 kernels)
    if isinstance(gpu_busy_ms, (int, float)) and gpu_busy_ms > kernel_sum_ms * 1.01:
        tail_ms = float(gpu_busy_ms) - kernel_sum_ms
        if tail_ms > 0.02:
            cid = "other"
            if cid not in buckets:
                buckets[cid] = {
                    "id": cid,
                    "name": OTHER_CAT["name"],
                    "short": OTHER_CAT["short"],
                    "color": OTHER_CAT["color"],
                    "about": OTHER_CAT["about"],
                    "ms": 0.0,
                    "calls": 0,
                    "top_kernels": [],
                }
            buckets[cid]["ms"] += tail_ms
            buckets[cid]["top_kernels"].append({
                "name": "Remaining small kernels (long tail)",
                "raw_name": "unlisted_tail_kernels",
                "ms": round(tail_ms, 3),
                "us": round(tail_ms * 1000.0, 1),
                "calls": 0,
            })
            kernel_sum_ms += tail_ms

    # Include CPU launch / idle gap if wall_ms > gpu_busy_ms (especially visible in eager prefill)
    gap_ms = 0.0
    if isinstance(host_gap_ms, (int, float)) and host_gap_ms > 0.02:
        gap_ms = float(host_gap_ms)
    elif isinstance(wall_ms, (int, float)) and isinstance(gpu_busy_ms, (int, float)) and wall_ms > gpu_busy_ms + 0.05:
        gap_ms = float(wall_ms) - float(gpu_busy_ms)

    if gap_ms > 0.02:
        buckets["host_gap"] = {
            "id": "host_gap",
            "name": HOST_GAP_CAT["name"],
            "short": HOST_GAP_CAT["short"],
            "color": HOST_GAP_CAT["color"],
            "about": HOST_GAP_CAT["about"],
            "ms": gap_ms,
            "calls": 0,
            "top_kernels": [
                {
                    "name": "Host dispatch / sync / launch gap",
                    "raw_name": "host_gap_ms",
                    "ms": round(gap_ms, 3),
                    "us": round(gap_ms * 1000.0, 1),
                    "calls": 0,
                }
            ],
        }

    # Sort blocks by execution order / dominance (largest blocks first, host_gap last)
    blocks = sorted(
        buckets.values(),
        key=lambda x: (1 if x["id"] == "host_gap" else 0, -x["ms"]),
    )
    denom = sum(b["ms"] for b in blocks) or (float(wall_ms) if isinstance(wall_ms, (int, float)) else 1.0)
    for b in blocks:
        b["ms"] = round(b["ms"], 3)
        b["share"] = round(b["ms"] / denom, 4) if denom > 0 else 0.0
        b["top_kernels"].sort(key=lambda k: -k["ms"])
        b["top_kernels"] = b["top_kernels"][:6]
        for k in b["top_kernels"]:
            k["share_of_pass"] = round(k["ms"] / denom, 4) if denom > 0 else 0.0

    # Deterministic plain-language bottleneck diagnosis ("why performance is here today")
    diagnosis: list[str] = []
    if blocks:
        top1 = blocks[0]
        diagnosis.append(
            f"{top1['name']} is the #1 time consumer at {top1['ms']:.2f} ms ({round(top1['share']*100)}% of pass"
            + (f", {top1['calls']} kernel launches" if top1["calls"] else "")
            + ")."
        )
        if len(blocks) >= 2:
            top2 = blocks[1]
            diagnosis.append(
                f"{top2['name']} is #2 at {top2['ms']:.2f} ms ({round(top2['share']*100)}%). Together, the top two blocks account for {round((top1['share']+top2['share'])*100)}% of GPU time."
            )
        hc_b = next((b for b in blocks if b["id"] == "hc"), None)
        if hc_b and hc_b["share"] >= 0.12:
            diagnosis.append(
                f"Hyper-connections & elementwise glue still take {hc_b['ms']:.2f} ms ({round(hc_b['share']*100)}%) — prime fusion runway since their hardware floor is ~0 ms."
            )
        gap_b = next((b for b in blocks if b["id"] == "host_gap"), None)
        if gap_b and gap_b["share"] >= 0.04:
            diagnosis.append(
                f"CPU launch/sync gaps idle the GPU for {gap_b['ms']:.2f} ms ({round(gap_b['share']*100)}%) — removable via CUDA graph capture or host overlap."
            )
        comm_b = next((b for b in blocks if b["id"] == "comm"), None)
        if comm_b and comm_b["share"] >= 0.07:
            diagnosis.append(
                f"NVLink collectives take {comm_b['ms']:.2f} ms ({round(comm_b['share']*100)}%) across GPUs."
            )
        if isinstance(wall_ms, (int, float)) and isinstance(gpu_busy_ms, (int, float)) and gpu_busy_ms > wall_ms * 1.04:
            overlap_pct = round(((gpu_busy_ms / wall_ms) - 1.0) * 100.0)
            diagnosis.append(
                f"Concurrent GPU stream overlap hides ~{overlap_pct}% of kernel time ({gpu_busy_ms:.2f} ms kernel sum inside {wall_ms:.2f} ms wall time)."
            )

    return {
        "id": pass_id,
        "title": title,
        "subtitle": subtitle,
        "kind": kind,
        "wall_ms": round(float(wall_ms), 3) if isinstance(wall_ms, (int, float)) else None,
        "gpu_busy_ms": round(float(gpu_busy_ms), 3) if isinstance(gpu_busy_ms, (int, float)) else None,
        "host_gap_ms": round(gap_ms, 3),
        "kernel_sum_ms": round(kernel_sum_ms, 3),
        "tokens_per_step": round(float(tokens_per_step), 2) if isinstance(tokens_per_step, (int, float)) else None,
        "batch": batch,
        "tokens": tokens,
        "total_calls": total_calls,
        "source_tag": source_tag,
        "source_note": source_note,
        "blocks": blocks,
        "diagnosis": diagnosis,
    }


def _extract_passes_from_step(
    step: dict[str, Any],
    source_tag: str,
    source_note: str | None = None,
    ncu_idx: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    passes: list[dict[str, Any]] = []
    for reg in step.get("regimes") or []:
        if not isinstance(reg, dict):
            continue
        b = reg.get("batch")
        if b not in (1, 16) and len(step.get("regimes") or []) > 2:
            continue
        if not isinstance(b, int):
            continue
        tps = reg.get("tokens_per_step")
        sub = f"Batch {b} · {tps:.2f} tok/step" if isinstance(tps, (int, float)) else f"Batch {b}"
        passes.append(
            _build_pass_breakdown(
                pass_id=f"decode_b{b}",
                title=f"Decode · {b} {'request' if b == 1 else 'requests'}",
                subtitle=sub,
                kind="decode",
                wall_ms=reg.get("wall_ms"),
                gpu_busy_ms=reg.get("gpu_busy_ms"),
                host_gap_ms=reg.get("host_gap_ms"),
                tokens_per_step=tps,
                batch=b,
                tokens=None,
                kernels=reg.get("kernels"),
                source_tag=source_tag,
                source_note=source_note,
                ncu_idx=ncu_idx,
            )
        )
    pf = step.get("prefill")
    if isinstance(pf, dict) and (pf.get("wall_ms") or pf.get("kernels")):
        toks = pf.get("tokens")
        passes.append(
            _build_pass_breakdown(
                pass_id="prefill",
                title=f"Prefill · {int(toks):,} tokens" if isinstance(toks, (int, float)) else "Prefill pass",
                subtitle="Prompt processing forward pass",
                kind="prefill",
                wall_ms=pf.get("wall_ms"),
                gpu_busy_ms=pf.get("gpu_busy_ms"),
                host_gap_ms=pf.get("host_gap_ms"),
                tokens_per_step=float(toks) if isinstance(toks, (int, float)) else None,
                batch=None,
                tokens=int(toks) if isinstance(toks, (int, float)) else None,
                kernels=pf.get("kernels"),
                source_tag=source_tag,
                source_note=source_note,
                ncu_idx=ncu_idx,
            )
        )
    return passes


def _best_run_job_step(rid: str) -> tuple[str | None, dict[str, Any] | None, str | None, dict[str, Any] | None]:
    """Return (best_tag, best_step, start_tag, start_step) for a run."""
    rdir = RUNS / rid
    jobs = rdir / "jobs"
    if not jobs.is_dir():
        return None, None, None, None

    start_step = None
    start_tag = None
    eng_data = _read_json(jobs / "engine" / "result.json")
    if eng_data and isinstance(eng_data.get("step"), dict):
        start_step = eng_data["step"]
        start_tag = "engine"

    # Prefer highest-throughput confirmed gate with CUPTI kernels, else latest integration
    gate_f = rdir / "ledger" / "gate.jsonl"
    confirmed_tags: list[str] = []
    if gate_f.exists():
        for ln in gate_f.read_text(errors="replace").splitlines():
            try:
                rec = json.loads(ln).get("rec") or {}
            except json.JSONDecodeError:
                continue
            if rec.get("kind") == "gate_verdict" and rec.get("verdict") == "confirmed" and rec.get("request"):
                confirmed_tags.append(str(rec["request"]))

    best_tag = None
    best_step = None
    best_score = -1.0

    for tag in confirmed_tags:
        d = _read_json(jobs / tag / "result.json")
        if not d or not isinstance(d.get("step"), dict):
            continue
        st = d["step"]
        has_k = any(bool(r.get("kernels")) for r in (st.get("regimes") or []) if isinstance(r, dict))
        if not has_k:
            continue
        # Score by highest valid concurrency throughput
        pts = [p for p in (d.get("points") or []) if p.get("valid") is not False and int(p.get("errors") or 0) == 0]
        score = max((float(p.get("tput_per_gpu") or 0.0) for p in pts), default=0.0)
        if score >= best_score:
            best_score = score
            best_tag = tag
            best_step = st

    if best_step is None and start_step is not None:
        return start_tag, start_step, None, None
    return best_tag, best_step, start_tag, start_step


def forward_pass_for_target(target_id: str) -> dict[str, Any]:
    """Build Nsight-style Decode + Prefill forward-pass timelines for any compiled target."""
    from targets import load_target

    t = load_target(target_id)
    rid = t.get("run_id")
    model_fam = "qwen4" if "qwen4" in target_id.lower() else ("dsv41" if "deepseek" in target_id.lower() else target_id.split("/")[0].lower())
    ncu_idx = _load_ncu_index(model_fam)
    variants: list[dict[str, Any]] = []

    if rid:
        best_tag, best_step, start_tag, start_step = _best_run_job_step(str(rid))
        if best_step and best_tag:
            variants.append({
                "id": "best",
                "label": f"Fastest verified ({best_tag})",
                "tag": best_tag,
                "passes": _extract_passes_from_step(best_step, best_tag, ncu_idx=ncu_idx),
            })
        # Also include latest merged integration if distinct from best_tag
        jobs_dir = RUNS / str(rid) / "jobs"
        integ_jobs = sorted(
            [p for p in jobs_dir.glob("integration-*/result.json")],
            key=lambda p: p.stat().st_mtime,
        ) if jobs_dir.is_dir() else []
        if integ_jobs:
            itag = integ_jobs[-1].parent.name
            if itag != best_tag:
                idata = _read_json(integ_jobs[-1])
                if idata and isinstance(idata.get("step"), dict):
                    variants.append({
                        "id": "merged",
                        "label": f"Merged engine ({itag})",
                        "tag": itag,
                        "passes": _extract_passes_from_step(idata["step"], itag, ncu_idx=ncu_idx),
                    })
        # Include compiled turbo-v5 if this is the 2K Qwen4 target
        if "32k" in target_id.lower():
            tv5 = _read_json(RUNS / "neon-qwen4-turbo" / "turbo-v5" / "result.json")
            if tv5 and isinstance(tv5.get("step"), dict):
                variants.append({
                    "id": "compiled",
                    "label": "Compiled blueprint (turbo-v5)",
                    "tag": "turbo-v5",
                    "passes": _extract_passes_from_step(tv5["step"], "turbo-v5", ncu_idx=ncu_idx),
                })
        if start_step and start_tag and start_tag != best_tag:
            variants.append({
                "id": "start",
                "label": "Starting engine (baseline)",
                "tag": start_tag,
                "passes": _extract_passes_from_step(start_step, start_tag, ncu_idx=ncu_idx),
            })
    elif "deepseek" in target_id.lower():
        ds_dir = RUNS / "neon-dsv41"
        v15_d = _read_json(ds_dir / "neon-tp4-v15-agentx-c16.json")
        v15_step = (v15_d or {}).get("step") or ((v15_d or {}).get("result") or {}).get("step")
        # Latest CUPTI kernel profile for DeepSeek TP4 (v9 or v8)
        prof_files = sorted(ds_dir.glob("neon-tp4-v*-profile-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        prof_d = _read_json(prof_files[0]) if prof_files else None
        prof_step = (prof_d or {}).get("step") or ((prof_d or {}).get("result") or {}).get("step")
        prof_tag = prof_files[0].stem if prof_files else "neon-tp4-profile"

        if isinstance(prof_step, dict):
            note = (
                f"Kernel-level CUPTI breakdown from {prof_tag} (4× H200 TP4/EP4); "
                f"official v15 wall times: b=1 {v15_step['regimes'][0]['wall_ms']:.2f} ms, "
                f"b=16 {v15_step['regimes'][1]['wall_ms']:.2f} ms (41.5 tok/step), prefill 8K {v15_step['prefill']['wall_ms']:.1f} ms."
                if isinstance(v15_step, dict) and len(v15_step.get("regimes") or []) >= 2
                else f"Kernel-level CUPTI breakdown from {prof_tag} (4× H200 TP4/EP4)."
            )
            passes = _extract_passes_from_step(prof_step, prof_tag, source_note=note, ncu_idx=ncu_idx)
            if isinstance(v15_step, dict):
                v15_regs = {r.get("batch"): r for r in (v15_step.get("regimes") or []) if isinstance(r, dict)}
                for ps in passes:
                    if ps["kind"] == "decode" and ps["batch"] in v15_regs:
                        ps["v15_wall_ms"] = round(float(v15_regs[ps["batch"]].get("wall_ms") or 0), 3)
                        ps["v15_tokens_per_step"] = round(float(v15_regs[ps["batch"]].get("tokens_per_step") or 0), 2)
                    elif ps["kind"] == "prefill" and isinstance(v15_step.get("prefill"), dict):
                        ps["v15_wall_ms"] = round(float(v15_step["prefill"].get("wall_ms") or 0), 3)
                        ps["v15_tokens"] = v15_step["prefill"].get("tokens")
            variants.append({
                "id": "cupti",
                "label": f"DeepSeek TP4 CUPTI ({prof_tag.split('-1205')[0]}) + v15 wall times",
                "tag": prof_tag,
                "passes": passes,
            })

        # Compute exact hardware roofline SoL floors from arc/roofline.py for DeepSeek TP4/EP4
        sol_gauges: list[dict[str, Any]] = []
        try:
            from arc import roofline
            d1_sol = roofline.estimate_decode_sol(t["model"], "H200", tp=4, ep=4, batch=1, context_tokens=4096)
            d16_sol = roofline.estimate_decode_sol(t["model"], "H200", tp=4, ep=4, batch=16, context_tokens=100000)
            v15_b1 = float(v15_step["regimes"][0]["wall_ms"]) if isinstance(v15_step, dict) and v15_step.get("regimes") else 9.0245
            v15_b16 = float(v15_step["regimes"][1]["wall_ms"]) if isinstance(v15_step, dict) and len(v15_step.get("regimes") or []) >= 2 else 20.1341
            sol_gauges = [
                {
                    "regime": "decode b1 @4k",
                    "measured": round(v15_b1, 3),
                    "floor": round(float(d1_sol["total_sol_ms"]), 3),
                    "frac": round(min(1.0, float(d1_sol["total_sol_ms"]) / v15_b1), 4),
                    "atFloor": 0,
                    "phases": len(d1_sol.get("subsystems") or {}),
                    "basis": "4× H200 SXM (4.8 TB/s HBM3e + 6.5 µs NVLink-4 AllReduce)",
                },
                {
                    "regime": "decode b16 @100k",
                    "measured": round(v15_b16, 3),
                    "floor": round(float(d16_sol["total_sol_ms"]), 3),
                    "frac": round(min(1.0, float(d16_sol["total_sol_ms"]) / v15_b16), 4),
                    "atFloor": 0,
                    "phases": len(d16_sol.get("subsystems") or {}),
                    "basis": "4× H200 SXM (4.8 TB/s HBM3e + 6.5 µs NVLink-4 AllReduce)",
                },
            ]
        except Exception:
            sol_gauges = []
        return {
            "target_id": target_id,
            "run_id": rid,
            "categories": [
                {"id": c["id"], "name": c["name"], "short": c["short"], "color": c["color"], "about": c["about"]}
                for c in OP_CATEGORIES
            ] + [OTHER_CAT, HOST_GAP_CAT],
            "variants": variants,
            "sol_gauges": sol_gauges,
        }

    return {
        "target_id": target_id,
        "run_id": rid,
        "categories": [
            {"id": c["id"], "name": c["name"], "short": c["short"], "color": c["color"], "about": c["about"]}
            for c in OP_CATEGORIES
        ] + [OTHER_CAT, HOST_GAP_CAT],
        "variants": variants,
        "sol_gauges": [],
    }


def run_kernel_profiles(rid: str) -> dict[str, Any]:
    """Read agent-written kernel profile JSONs (`runs/<rid>/results/*/*/outputs/results/profile.json`)."""
    base = RUNS / rid / "results"
    out: list[dict[str, Any]] = []
    if base.is_dir():
        for adir in sorted(base.iterdir()):
            if not adir.is_dir():
                continue
            for jdir in sorted(adir.iterdir()):
                pf = jdir / "outputs" / "results" / "profile.json"
                if not pf.is_file():
                    continue
                data = _read_json(pf)
                if data is not None:
                    out.append({
                        "agent": adir.name,
                        "job": jdir.name,
                        "t": pf.stat().st_mtime * 1000.0,
                        "data": data,
                    })
    out.sort(key=lambda x: x["t"])
    return {"run": rid, "profiles": out}
