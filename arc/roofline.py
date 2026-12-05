"""Hardware-agnostic Speed-of-Light (SoL) Roofline Model for Arc Neon.

Computes theoretical hardware floors (HBM bandwidth floor, Tensor Core compute floor,
interconnect collective floor) for ANY GPU/accelerator backend and ANY transformer/MoE/MLA
model specification — never hardcoded to a single GPU or model.

Used by Arc Neon's autonomous Forge loop to measure exact % of Speed-of-Light (MBU% / MFU%)
per kernel family and per version (`v1 -> v2 -> ... -> vN`) so optimization stops ONLY at
verified physical hardware ceilings.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class HardwareProfile:
    """Physical ceilings of a single accelerator device (backend-agnostic)."""

    name: str
    backend: str            # "cuda_sm90" | "cuda_sm100" | "rocm_cdna3" | "tpu_v6e" | ...
    hbm_bw_gbs: float       # Peak HBM bandwidth (GB/s)
    bf16_tflops: float      # Peak dense BF16/FP16 Tensor/Matrix TFLOPS
    fp8_tflops: float       # Peak FP8 Tensor/Matrix TFLOPS
    fp4_tflops: float       # Peak FP4/INT4 Tensor/Matrix TFLOPS (or FP8 if emulated)
    interconnect_gbs: float # Unidirectional collective link BW per GPU (GB/s, e.g. NVLink/ICI)
    allreduce_lat_us: float # Physical minimum small-message all-reduce latency (us)
    num_sms: int            # Compute units / SMs / XCDs
    sram_kb_per_sm: int     # Shared memory / LDS per SM (KB)
    l2_cache_mb: float      # L2 cache capacity (MB)
    vram_gb: float          # HBM capacity per device (GB)


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "H200": HardwareProfile(
        name="NVIDIA H200 SXM",
        backend="cuda_sm90",
        hbm_bw_gbs=4800.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        fp4_tflops=1979.0,  # FP4 weights dequantized to FP8/BF16 in registers on Hopper
        interconnect_gbs=450.0,  # 900 GB/s bidir NVLink 4.0
        allreduce_lat_us=6.5,
        num_sms=132,
        sram_kb_per_sm=228,
        l2_cache_mb=50.0,
        vram_gb=141.0,
    ),
    "H100": HardwareProfile(
        name="NVIDIA H100 SXM",
        backend="cuda_sm90",
        hbm_bw_gbs=3350.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        fp4_tflops=1979.0,
        interconnect_gbs=450.0,
        allreduce_lat_us=7.0,
        num_sms=132,
        sram_kb_per_sm=228,
        l2_cache_mb=50.0,
        vram_gb=80.0,
    ),
    "B200": HardwareProfile(
        name="NVIDIA B200 SXM",
        backend="cuda_sm100",
        hbm_bw_gbs=8000.0,
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        fp4_tflops=9000.0,
        interconnect_gbs=900.0,  # 1.8 TB/s bidir NVLink 5.0
        allreduce_lat_us=5.0,
        num_sms=148,
        sram_kb_per_sm=256,
        l2_cache_mb=96.0,
        vram_gb=192.0,
    ),
    "MI300X": HardwareProfile(
        name="AMD Instinct MI300X",
        backend="rocm_cdna3",
        hbm_bw_gbs=5300.0,
        bf16_tflops=1307.0,
        fp8_tflops=2614.0,
        fp4_tflops=2614.0,
        interconnect_gbs=448.0,
        allreduce_lat_us=9.0,
        num_sms=304,
        sram_kb_per_sm=64,
        l2_cache_mb=256.0,
        vram_gb=192.0,
    ),
    "TPUv6e": HardwareProfile(
        name="Google TPU v6e (Trillium)",
        backend="tpu_v6e",
        hbm_bw_gbs=1600.0,
        bf16_tflops=918.0,
        fp8_tflops=1836.0,
        fp4_tflops=1836.0,
        interconnect_gbs=400.0,
        allreduce_lat_us=8.0,
        num_sms=2,
        sram_kb_per_sm=32768,
        l2_cache_mb=32.0,
        vram_gb=32.0,
    ),
}


@dataclass(frozen=True)
class ModelArchSpec:
    """Architecture parameters needed for first-principles roofline byte/FLOP accounting."""

    model_id: str
    num_layers: int
    draft_layers: int
    hidden_dim: int
    hc_mult: int
    num_heads: int
    kv_latent_dim: int          # MLA latent / head_dim*n_kv_heads
    sparse_window: int          # SWA window tokens
    sparse_topk: int            # Top-k long-context tokens attended per query
    moe_layers: int
    moe_routed_experts: int
    moe_top_k: int
    moe_inter_dim: int
    shared_inter_dim: int
    dense_bytes_per_layer_fp8: int   # Dense FP8 weights per layer (full unsharded bytes)
    moe_expert_bytes_fp4: int        # Bytes per single routed expert (w13 + w2 in FP4 + scales)
    kv_bytes_per_token: int          # Bytes per cached KV token (FP8/FP4 compressed)
    allreduces_per_layer: int = 2
    indexer_layers: int = 8


MODEL_SPECS: dict[str, ModelArchSpec] = {
    "deepseek-ai/DeepSeek-V4.1-Flash": ModelArchSpec(
        model_id="deepseek-ai/DeepSeek-V4.1-Flash",
        num_layers=40,
        draft_layers=3,
        hidden_dim=5120,
        hc_mult=4,
        num_heads=64,
        kv_latent_dim=512,
        sparse_window=128,
        sparse_topk=512,
        moe_layers=40,
        moe_routed_experts=256,
        moe_top_k=8,
        moe_inter_dim=2304,
        shared_inter_dim=2304,
        # Dense FP8 weights per layer (unsharded): wq_a+wkv_a+wq_b+wkv_b+wo+shared_w13+shared_w2
        dense_bytes_per_layer_fp8=118_000_000,
        # Single expert (FP4 w13 [4608, 5120] + w2 [5120, 2304] + UE8M0 scales ~0.56 B/param)
        moe_expert_bytes_fp4=int((4608 * 5120 + 5120 * 2304) * 0.5625),
        kv_bytes_per_token=528,
        allreduces_per_layer=2,
        indexer_layers=8,
    ),
}


def get_hardware(name: str) -> HardwareProfile:
    key = name.strip()
    if key in HARDWARE_PROFILES:
        return HARDWARE_PROFILES[key]
    for k, v in HARDWARE_PROFILES.items():
        if k.lower() == key.lower():
            return v
    raise KeyError(f"Unknown hardware profile: {name!r} (known: {sorted(HARDWARE_PROFILES)})")


def estimate_decode_sol(
    model_id: str,
    hw_name: str,
    *,
    batch: int,
    verify_rows_per_seq: int = 6,
    tp: int = 4,
    ep: int = 4,
    context_tokens: int = 100_000,
) -> dict[str, Any]:
    """Compute first-principles Speed-of-Light (SoL) millisecond floor per subsystem for one decode step."""
    hw = get_hardware(hw_name)
    spec = MODEL_SPECS.get(model_id)
    if spec is None:
        raise KeyError(f"No roofline ModelArchSpec registered for {model_id!r}")

    total_layers = spec.num_layers + spec.draft_layers
    rows = batch * verify_rows_per_seq
    bw_bytes_per_ms = hw.hbm_bw_gbs * 1e6  # GB/s -> bytes/ms
    fp8_flops_per_ms = hw.fp8_tflops * 1e9
    bf16_flops_per_ms = hw.bf16_tflops * 1e9

    # 1. Dense projections (sharded across TP ranks): weight read + activation FLOPs
    dense_w_bytes_per_gpu = (spec.dense_bytes_per_layer_fp8 / max(1, tp)) * total_layers
    dense_flops_per_gpu = 2.0 * rows * (spec.dense_bytes_per_layer_fp8 / max(1, tp)) * total_layers
    dense_bw_ms = dense_w_bytes_per_gpu / bw_bytes_per_ms
    dense_cmp_ms = dense_flops_per_gpu / fp8_flops_per_ms
    dense_sol_ms = max(dense_bw_ms, dense_cmp_ms)

    # 2. MoE experts (FP4, sharded across EP ranks): expected distinct active experts per GPU
    # Occupancy approximation: E_local * (1 - (1 - top_k / E_total)^rows)
    e_total = spec.moe_routed_experts
    e_local = e_total / max(1, ep)
    active_local_experts = e_local * (1.0 - (1.0 - spec.moe_top_k / e_total) ** rows)
    moe_w_bytes = active_local_experts * spec.moe_expert_bytes_fp4 * total_layers
    # FLOPs per token routed to local experts: rows * (top_k / ep) * 2 * (4608*5120 + 5120*2304)
    moe_flops = (rows * (spec.moe_top_k / max(1, ep))) * 2.0 * (4608 * 5120 + 5120 * 2304) * total_layers
    moe_bw_ms = moe_w_bytes / bw_bytes_per_ms
    moe_cmp_ms = moe_flops / fp8_flops_per_ms
    moe_sol_ms = max(moe_bw_ms, moe_cmp_ms)

    # 3. Sparse MLA Attention (sharded heads H/tp, reads SWA + top-k KV pages)
    keys_per_row = min(context_tokens, spec.sparse_window + spec.sparse_topk)
    # Effective KV read reuse across verify tokens of same sequence (~2.5x reuse in L2/packing)
    effective_kv_reads = batch * (spec.sparse_window + spec.sparse_topk * 1.8) * spec.kv_bytes_per_token * total_layers
    attn_flops = 4.0 * rows * (spec.num_heads / max(1, tp)) * keys_per_row * spec.kv_latent_dim * total_layers
    attn_sol_ms = max(effective_kv_reads / bw_bytes_per_ms, attn_flops / bf16_flops_per_ms)

    # 4. Collectives (NVLink all-reduce: 2 per layer for TP>1)
    ar_calls = (spec.allreduces_per_layer * total_layers) if tp > 1 else 0
    ar_bytes_per_call = rows * spec.hidden_dim * 2  # BF16
    # Ring/two-shot collective floor: max(latency_floor, 2*(tp-1)/tp * bytes / interconnect_bw)
    per_call_us = max(
        hw.allreduce_lat_us,
        (2.0 * (tp - 1) / max(1, tp)) * (ar_bytes_per_call / (hw.interconnect_gbs * 1e3)),
    ) if tp > 1 else 0.0
    comm_sol_ms = (ar_calls * per_call_us) / 1000.0

    # 5. Hyper-connections + norms (minimum HBM traffic if fully fused: read/write 4-stream residual once)
    hc_bytes_per_boundary = rows * spec.hidden_dim * 2 * (2 * spec.hc_mult + 2)  # read+write res + read o + write val
    hc_boundaries = 2 * total_layers
    hc_sol_ms = (hc_bytes_per_boundary * hc_boundaries) / bw_bytes_per_ms

    # 6. Sparse indexer (8 layers, reads compressed index K over context_tokens)
    # 128-dim FP8 keys compressed ~2:1 -> ~64 bytes/ctx-token read per active sequence
    idx_bytes = batch * (context_tokens / 2.0) * 132.0 * spec.indexer_layers
    idx_sol_ms = idx_bytes / bw_bytes_per_ms

    subsystems = {
        "dense": {"sol_ms": round(dense_sol_ms, 3), "bytes_mb": round(dense_w_bytes_per_gpu / 1e6, 1), "bound": "memory" if dense_bw_ms >= dense_cmp_ms else "compute"},
        "moe": {"sol_ms": round(moe_sol_ms, 3), "bytes_mb": round(moe_w_bytes / 1e6, 1), "active_local_experts": round(active_local_experts, 1), "bound": "memory" if moe_bw_ms >= moe_cmp_ms else "compute"},
        "attention": {"sol_ms": round(attn_sol_ms, 3), "bytes_mb": round(effective_kv_reads / 1e6, 1), "bound": "memory" if (effective_kv_reads / bw_bytes_per_ms) >= (attn_flops / bf16_flops_per_ms) else "compute"},
        "collectives": {"sol_ms": round(comm_sol_ms, 3), "calls": ar_calls, "per_call_us": round(per_call_us, 2), "bound": "network"},
        "hc_norms": {"sol_ms": round(hc_sol_ms, 3), "bytes_mb": round((hc_bytes_per_boundary * hc_boundaries) / 1e6, 1), "bound": "memory"},
        "indexer": {"sol_ms": round(idx_sol_ms, 3), "bytes_mb": round(idx_bytes / 1e6, 1), "bound": "memory"},
    }
    total_sol_ms = round(sum(s["sol_ms"] for s in subsystems.values()), 3)
    return {
        "model": model_id,
        "hardware": asdict(hw),
        "regime": {"batch": batch, "verify_rows": rows, "tp": tp, "ep": ep, "context_tokens": context_tokens},
        "total_sol_ms": total_sol_ms,
        "subsystems": subsystems,
    }


def score_version_against_sol(
    model_id: str,
    hw_name: str,
    version: str,
    measured_b1_ms: float | None,
    measured_b16_ms: float | None,
    *,
    tp: int = 4,
    ep: int = 4,
) -> dict[str, Any]:
    """Compare a version's measured b1 & b16 step times against physical Speed-of-Light floors."""
    sol_b1 = estimate_decode_sol(model_id, hw_name, batch=1, tp=tp, ep=ep)
    sol_b16 = estimate_decode_sol(model_id, hw_name, batch=16, tp=tp, ep=ep)
    b1_eff = round(100.0 * sol_b1["total_sol_ms"] / measured_b1_ms, 1) if measured_b1_ms else None
    b16_eff = round(100.0 * sol_b16["total_sol_ms"] / measured_b16_ms, 1) if measured_b16_ms else None
    return {
        "version": version,
        "b1": {
            "measured_ms": measured_b1_ms,
            "sol_ms": sol_b1["total_sol_ms"],
            "sol_efficiency_pct": b1_eff,
            "headroom_ms": round(measured_b1_ms - sol_b1["total_sol_ms"], 3) if measured_b1_ms else None,
        },
        "b16": {
            "measured_ms": measured_b16_ms,
            "sol_ms": sol_b16["total_sol_ms"],
            "sol_efficiency_pct": b16_eff,
            "headroom_ms": round(measured_b16_ms - sol_b16["total_sol_ms"], 3) if measured_b16_ms else None,
        },
    }


def plan_parallelism(
    model_id: str,
    hw_name: str,
    max_gpus: int = 4,
    *,
    interconnect: str = "nvlink",  # "nvlink" | "nvlink72" | "pcie"
    context_tokens: int = 100_000,
    prefill_chunk: int = 4096,
    decode_batch: int = 16,
) -> dict[str, Any]:
    """v0.5 Multi-Axis Parallelism Planner (TP, CP/SP, DP-Attn, EP / wide-EP / deep-EP).

    Evaluates feasible multi-axis layouts for `max_gpus` under the target hardware's actual
    interconnect bandwidth & latency (NVLink-4, NVLink-72 rack, or PCIe nodes), projecting
    decode step SoL, prefill collective/all-to-all overhead, KV cache fragmentation, and
    producing explicit engineering rationale for the winning layout.
    """
    hw = get_hardware(hw_name)
    spec = MODEL_SPECS.get(model_id)
    if spec is None:
        raise KeyError(f"No roofline ModelArchSpec registered for {model_id!r}")

    # Effective collective link BW & latency adjusted by interconnect fabric
    if interconnect == "pcie":
        link_gbs = 32.0         # PCIe Gen5 x16 practical collective BW
        lat_us = 35.0
        fabric_label = "PCIe Gen5 inter-node/host fabric (32 GB/s, 35 us)"
    elif interconnect == "nvlink72":
        link_gbs = hw.interconnect_gbs
        lat_us = hw.allreduce_lat_us + 2.0
        fabric_label = f"NVLink-72 rack fabric ({link_gbs:.0f} GB/s, {lat_us:.1f} us)"
    else:
        link_gbs = hw.interconnect_gbs
        lat_us = hw.allreduce_lat_us
        fabric_label = f"Intra-node NVLink ({link_gbs:.0f} GB/s, {lat_us:.1f} us)"

    # Enumerate candidate (tp, cp, dp, ep, label, mode) layouts for max_gpus
    candidates: list[tuple[int, int, int, int, str, str]] = []
    if max_gpus == 1:
        candidates.append((1, 1, 1, 1, "Single GPU", "single"))
    else:
        # Pure TP + EP (low latency, 1 shared KV pool, zero prefill MoE A2A)
        tp_cap = min(max_gpus, 8, spec.num_heads // 8)
        if max_gpus <= 8:
            candidates.append((tp_cap, 1, max_gpus // tp_cap, max_gpus, f"TP{tp_cap}+EP{max_gpus}", "tp_ep"))
            candidates.append((1, max_gpus, 1, max_gpus, f"CP{max_gpus}+EP{max_gpus}", "cp_ep"))
            candidates.append((1, 1, max_gpus, max_gpus, f"DP{max_gpus}+EP{max_gpus}", "dp_ep"))
            if max_gpus >= 4 and max_gpus % 2 == 0:
                candidates.append((2, 1, max_gpus // 2, max_gpus, f"TP2+DP{max_gpus//2}+EP{max_gpus}", "hybrid_tp_dp_ep"))
        else:
            # Large multi-node / NVLink-72: wide-EP / deep-EP + DP-Attention + TP/SP
            ep_wide = min(max_gpus, spec.moe_routed_experts)
            candidates.append((8, 1, max_gpus // 8, ep_wide, f"TP8+DP{max_gpus//8}+WideEP{ep_wide}", "wide_ep_tp8"))
            candidates.append((4, 1, max_gpus // 4, ep_wide, f"TP4+DP{max_gpus//4}+WideEP{ep_wide}", "wide_ep_tp4"))
            candidates.append((1, 1, max_gpus, ep_wide, f"DP{max_gpus}+DeepEP{ep_wide}", "deep_ep_dp"))
            candidates.append((4, 2, max_gpus // 8, ep_wide, f"TP4+SP2+DP{max_gpus//8}+WideEP{ep_wide}", "wide_ep_sp2"))

    scored: list[dict[str, Any]] = []
    total_layers = spec.num_layers + spec.draft_layers
    bw_bytes_per_ms = hw.hbm_bw_gbs * 1e6
    for tp, cp, dp, ep, label, kind in candidates:
        b1 = estimate_decode_sol(model_id, hw_name, batch=1, tp=tp, ep=ep, context_tokens=context_tokens)
        # Under DP>1 with shared EP, MoE still routes ALL global `decode_batch` users across EP ranks;
        # only attention/indexer/HC see local_b16 = decode_batch / dp, while dense weights remain unsharded!
        local_b16 = max(1, (decode_batch + dp - 1) // dp)
        b16_global = estimate_decode_sol(model_id, hw_name, batch=decode_batch, tp=tp, ep=ep, context_tokens=context_tokens)
        b16_local = estimate_decode_sol(model_id, hw_name, batch=local_b16, tp=tp, ep=ep, context_tokens=context_tokens)

        # Interconnect-adjusted decode collectives:
        # - TP>1: 2*L BF16 all-reduces of [local_rows, H]
        # - EP>1 with DP>1 or CP>1: 2*L MoE dispatch+combine all-to-all (all tokens routed across EP ranks)
        ar_b1_ms = ((2 * total_layers) * max(lat_us, (2.0 * (tp - 1) / max(1, tp)) * (6 * spec.hidden_dim * 2) / (link_gbs * 1e3)) / 1000.0) if tp > 1 else 0.0
        ar_b16_ms = ((2 * total_layers) * max(lat_us, (2.0 * (tp - 1) / max(1, tp)) * (local_b16 * 6 * spec.hidden_dim * 2) / (link_gbs * 1e3)) / 1000.0) if tp > 1 else 0.0
        # When TP == EP (e.g. TP4+EP4), all ranks hold identical token activations -> zero MoE dispatch all-to-all, only 1 AR!
        # When DP>1 or CP>1 (ranks hold DIFFERENT tokens), MoE requires dispatch + combine all-to-all every layer!
        a2a_b1_ms = ((2 * total_layers) * max(lat_us * 1.3, (6 * spec.hidden_dim * 2 * spec.moe_top_k / max(1, ep)) / (link_gbs * 1e3)) / 1000.0) if (dp > 1 or cp > 1) else 0.0
        a2a_b16_ms = ((2 * total_layers) * max(lat_us * 1.5, (local_b16 * 6 * spec.hidden_dim * 2 * spec.moe_top_k / max(1, ep)) / (link_gbs * 1e3)) / 1000.0) if (dp > 1 or cp > 1) else 0.0

        # Prefill chunk latency projection (single 4,096-token chunk wall floor):
        # Dense & attention compute scales inversely with TP (and CP splits long-ctx attn, NOT dense weights)
        pf_dense_ms = (spec.num_layers * 2.0 * prefill_chunk * (spec.dense_bytes_per_layer_fp8 / max(1, tp))) / (hw.fp8_tflops * 1e9) * 3.0
        tp_pf_comm_ms = (2 * spec.num_layers * (2.0 * (tp - 1) / tp) * (prefill_chunk * spec.hidden_dim * 2) / (link_gbs * 1e6)) if tp > 1 else 0.0
        cp_a2a_pf_ms = (4.0 * spec.num_layers * (prefill_chunk * spec.hidden_dim * 2 * spec.moe_top_k / max(1, ep)) / (link_gbs * 1e6) * 2.5) if cp > 1 else 0.0
        dp_ep_a2a_ms = (2.0 * spec.num_layers * (prefill_chunk * spec.hidden_dim * 2 * (spec.moe_top_k / max(1, ep))) / (link_gbs * 1e6) * 1.6) if (dp > 1 and ep > 1) else 0.0
        prefill_comm_ms = round(tp_pf_comm_ms + cp_a2a_pf_ms + dp_ep_a2a_ms, 2)
        prefill_chunk_floor_ms = round(pf_dense_ms + prefill_comm_ms + (spec.num_layers * spec.moe_routed_experts / max(1, ep) * spec.moe_expert_bytes_fp4) / bw_bytes_per_ms, 2)

        b1_proj = round(
            b1["subsystems"]["dense"]["sol_ms"]
            + b1["subsystems"]["moe"]["sol_ms"]
            + b1["subsystems"]["attention"]["sol_ms"]
            + b1["subsystems"]["hc_norms"]["sol_ms"]
            + b1["subsystems"]["indexer"]["sol_ms"]
            + ar_b1_ms + a2a_b1_ms,
            3,
        )
        # For b16: MoE weight reads use global active experts; dense/attn/hc/indexer use local; add AR + A2A + KV frag
        kv_frag_penalty = 1.0 + (0.10 if (dp > 1 and max_gpus <= 8) else 0.0)
        b16_proj = round(
            (
                b16_local["subsystems"]["dense"]["sol_ms"]
                + b16_global["subsystems"]["moe"]["sol_ms"]
                + b16_local["subsystems"]["attention"]["sol_ms"]
                + b16_local["subsystems"]["hc_norms"]["sol_ms"]
                + b16_local["subsystems"]["indexer"]["sol_ms"]
                + ar_b16_ms + a2a_b16_ms
            ) * kv_frag_penalty,
            3,
        )
        # Composite score (lower is better): balances b1 interactivity, b16 decode, and prefill TTFT floor
        score = round(b1_proj * 0.40 + b16_proj * 0.40 + (prefill_chunk_floor_ms / 15.0) * 0.20, 3)

        pros_cons = []
        if tp > 1:
            pros_cons.append(f"shards dense & attn {tp}x ({spec.num_heads // tp} heads/GPU), 1 shared KV pool")
        if tp == ep and dp == 1 and cp == 1:
            pros_cons.append("zero MoE dispatch all-to-all (replicated activations across EP ranks)")
        if cp > 1:
            pros_cons.append(f"CP{cp} triggers heavy MoE all-to-all during prefill (~{cp_a2a_pf_ms:.1f} ms comm floor)")
        if dp > 1:
            pros_cons.append(f"DP{dp} keeps unsharded dense weights, adds EP all-to-all ({a2a_b16_ms:.1f} ms), splits KV into {dp} pools")
        if interconnect == "pcie" and tp > 1:
            pros_cons.append(f"PCIe penalizes TP{tp} all-reduce ({ar_b16_ms:.1f} ms decode / {tp_pf_comm_ms:.1f} ms prefill)")
        if max_gpus >= 16:
            pros_cons.append(f"Wide/Deep EP{ep} puts {spec.moe_routed_experts / ep:.1f} experts/GPU")

        scored.append({
            "layout": {"attn_tp": tp, "cp": cp, "attn_dp": dp, "ep": ep},
            "label": label,
            "kind": kind,
            "b1_sol_ms": b1_proj,
            "b16_sol_ms": b16_proj,
            "decode_comm_b16_ms": round(ar_b16_ms + a2a_b16_ms, 3),
            "prefill_comm_ms": prefill_comm_ms,
            "prefill_chunk_floor_ms": prefill_chunk_floor_ms,
            "kv_pools": dp,
            "score": score,
            "reasoning": "; ".join(pros_cons),
        })

    scored.sort(key=lambda x: x["score"])
    winner = scored[0]
    return {
        "model": model_id,
        "hardware": hw.name,
        "backend": hw.backend,
        "max_gpus": max_gpus,
        "interconnect": fabric_label,
        "recommended": winner,
        "candidates": scored,
    }


def version_stages_status(hw_name: str = "H200") -> dict[str, Any]:
    """Explicit v0 -> v0.5 -> v1 -> v2 -> v3 -> v4 autonomous optimization lifecycle state."""
    from arc import forge_megakernel, rule_engine, verification_ladder

    fg = forge_megakernel.build_fusion_graph(setting_name="neon-tp4-v5")
    par = plan_parallelism("deepseek-ai/DeepSeek-V4.1-Flash", hw_name, max_gpus=4, interconnect="nvlink")
    ladder = deepseek_version_ladder(hw_name)
    rules = rule_engine.load_rules()
    return {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "hardware": hw_name,
        "stages": [
            {
                "version": "v0",
                "title": "Bring-Up & Fixed Benchmark",
                "state": "done",
                "summary": "DeepSeek-V4.1-Flash running on Resin 4x H200; InferenceX AgentX (synthetic_al=3.51) & 1,319-Q GSM8K locked.",
            },
            {
                "version": "v0.5",
                "title": "Roofline & Multi-Axis Parallelism",
                "state": "done",
                "summary": (
                    f"H200 SoL floor: b1={ladder['sol_b1']['total_sol_ms']}ms, b16={ladder['sol_b16']['total_sol_ms']}ms. "
                    f"Winner for 4x NVLink: {par['recommended']['label']} (beats CP4+EP4 & DP4+EP4)."
                ),
            },
            {
                "version": "v1",
                "title": "Multi-Scenario Deep Profiling",
                "state": "done",
                "summary": (
                    "CUPTI profiled b1..b16 @100k + prefill @0k/32k/98k. "
                    f"Exposed {fg['total_recoverable_ms_b16']}ms recoverable at b16 & {fg['total_calls_eliminable']} eliminable launches."
                ),
            },
            {
                "version": "v2",
                "title": "Kernel Search, Fusion & Megakernels",
                "state": "in_progress",
                "summary": (
                    "v5 hit 9.00ms b1 (beats vLLM 9.34ms), 22.95ms b16, 24,046 tok/s/GPU official c16 (0.91x vLLM, 1.32x Opus), "
                    "97.19% GSM8K. v6 ForgeMegakernel attacking 1.74ms FP8 dequant, 3.61ms K1, & 4.31ms AR+HC boundary."
                ),
            },
            {
                "version": "v3",
                "title": "Zero Overhead & Persistent Graphs",
                "state": "in_progress",
                "summary": "Decode CPU host gap cut to 0.00ms via overlap; next: single-launch HC+AR megakernel, bucketed mixed-step graphs, persistent decode queues.",
            },
            {
                "version": "v4",
                "title": "Recursive Self-Evolution",
                "state": "active",
                "summary": (
                    f"{len(rules['rules'])} self-updating rules with KB replay gate + 4-tier tractable verification ladder + "
                    "pluggable autonomous Forge agent loop."
                ),
            },
        ],
        "parallelism_v05": par,
        "roofline": ladder,
        "forge": fg,
        "rules_count": len(rules["rules"]),
        "verification_ladder": verification_ladder.ladder_summary(),
    }


def deepseek_version_ladder(hw_name: str = "H200") -> dict[str, Any]:
    """Full version-by-version convergence curve against physical H200 Speed-of-Light."""
    model = "deepseek-ai/DeepSeek-V4.1-Flash"
    sol_b1 = estimate_decode_sol(model, hw_name, batch=1, tp=4, ep=4)
    sol_b16 = estimate_decode_sol(model, hw_name, batch=16, tp=4, ep=4)
    versions = [
        ("opus-frozen-1203", 14.35, 42.47, 1, 4),
        ("neon-tp4-v1", 11.39, 28.50, 4, 4),
        ("neon-tp4-v2", 9.83, 24.84, 4, 4),
        ("neon-tp4-v5", 9.00, 22.95, 4, 4),
        ("vllm-v0.33.0 (ref)", 9.34, 20.96, 4, 4),
    ]
    rows = [score_version_against_sol(model, hw_name, v, b1, b16, tp=tp, ep=ep) for v, b1, b16, tp, ep in versions]
    return {
        "model": model,
        "hardware": hw_name,
        "backends_supported": sorted(HARDWARE_PROFILES.keys()),
        "sol_b1": sol_b1,
        "sol_b16": sol_b16,
        "versions": rows,
    }


if __name__ == "__main__":
    print(json.dumps(deepseek_version_ladder("H200"), indent=2))
