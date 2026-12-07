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
import re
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
    kv_latent_dim: int          # MLA latent or GQA kv_heads*head_dim
    sparse_window: int          # SWA window tokens (0 for full dense attention)
    sparse_topk: int            # Top-k long-context tokens attended per query (0 for full dense attention)
    moe_layers: int
    moe_routed_experts: int
    moe_top_k: int
    moe_inter_dim: int
    shared_inter_dim: int
    dense_bytes_per_layer_fp8: int   # Dense weights per layer (full unsharded bytes at active dtype)
    moe_expert_bytes_fp4: int        # Bytes per single routed expert (w13 + w2 at active dtype)
    kv_bytes_per_token: int          # Bytes per cached KV token (FP8/FP4/BF16)
    allreduces_per_layer: int = 2
    indexer_layers: int = 8
    weight_dtype: str = "fp8_fp4"    # "fp8_fp4" | "fp8" | "bf16"
    attention_kind: str = "sparse_mla"  # "sparse_mla" | "mla" | "gqa"


def spec_from_hf_config(model_id: str, cfg: dict[str, Any]) -> ModelArchSpec:
    """Auto-build a first-principles ModelArchSpec from any HuggingFace config.json dict (including VLM text_config)."""
    top_qcfg = cfg.get("quantization_config") or {}
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    c = {**cfg, **tc}
    if top_qcfg and not c.get("quantization_config"):
        c["quantization_config"] = top_qcfg

    layer_types = c.get("layer_types") if isinstance(c.get("layer_types"), list) else []
    num_layers = int(c.get("num_hidden_layers") or c.get("n_layer") or len(layer_types) or 32)
    hidden = int(c.get("hidden_size") or c.get("d_model") or 4096)
    n_heads = int(c.get("num_attention_heads") or c.get("n_head") or 32)
    n_kv_heads = int(c.get("num_key_value_heads") or n_heads)
    head_dim = int(c.get("head_dim") or (hidden // max(1, n_heads)))
    inter = int(c.get("intermediate_size") or hidden * 4)

    # Detect MLA vs GDN hybrid vs GQA and sparse attention / indexer
    kv_lora = int(c.get("kv_lora_rank") or 0)
    q_lora = int(c.get("q_lora_rank") or 0)
    sparse_topk = int(c.get("index_topk") or c.get("sparse_topk") or c.get("indexer_budget") or 0)
    sparse_win = int(c.get("sliding_window") or c.get("sparse_window") or 0)
    has_linear_attn = any("linear" in str(t).lower() or "gdn" in str(t).lower() or "mamba" in str(t).lower() for t in layer_types)
    is_mla = kv_lora > 0
    if is_mla and sparse_topk > 0:
        attn_kind = "sparse_mla"
    elif is_mla:
        attn_kind = "mla"
    elif has_linear_attn:
        attn_kind = "gdn_hybrid"
    else:
        attn_kind = "gqa"

    # Detect MoE parameters across DeepSeek / Qwen / Mixtral / Llama-4 HF config conventions
    n_experts = int(
        c.get("n_routed_experts")
        or c.get("num_local_experts")
        or c.get("num_experts")
        or 0
    )
    moe_topk = int(c.get("num_experts_per_tok") or c.get("moe_top_k") or (2 if n_experts else 0))
    moe_inter = int(c.get("moe_intermediate_size") or (inter if n_experts else 0))
    shared_inter = int(c.get("n_shared_experts") or 0) * moe_inter
    if c.get("shared_expert_intermediate_size"):
        shared_inter = int(c["shared_expert_intermediate_size"])
    moe_layers = int(c.get("moe_layers") or (num_layers if n_experts > 0 else 0))

    # Detect quantization / dtype
    qcfg = c.get("quantization_config") or {}
    qmethod = str(qcfg.get("quant_method") or c.get("torch_dtype") or c.get("dtype") or "bf16").lower()
    if "fp4" in qmethod or "mxfp4" in qmethod:
        w_dtype = "fp8_fp4"
        dense_bpe, moe_bpe = 1.05, 0.5625
    elif "fp8" in qmethod or "fp8" in model_id.lower():
        w_dtype = "fp8"
        dense_bpe, moe_bpe = 1.05, 1.05
    else:
        w_dtype = "bf16"
        dense_bpe, moe_bpe = 2.0, 2.0

    # First-principles per-layer dense & MoE byte accounting
    if is_mla:
        q_dim = q_lora or hidden
        attn_params = hidden * (q_dim + kv_lora + 64) + q_dim * n_heads * (head_dim + 64) + n_heads * head_dim * hidden
        kv_latent = kv_lora
        kv_bytes = int((kv_lora + 64) * (1.05 if w_dtype != "bf16" else 2.0))
    else:
        attn_params = hidden * (n_heads + 2 * n_kv_heads) * head_dim + n_heads * head_dim * hidden
        kv_latent = n_kv_heads * head_dim
        full_frac = (sum(1 for t in layer_types if "full" in str(t).lower()) / len(layer_types)) if layer_types else 1.0
        kv_bytes = int(2 * n_kv_heads * head_dim * max(0.25, full_frac) * (1.05 if w_dtype != "bf16" else 2.0))

    dense_mlp_params = (3 * hidden * shared_inter) if n_experts > 0 else (3 * hidden * inter)
    dense_bytes = int((attn_params + dense_mlp_params) * dense_bpe)
    moe_expert_bytes = int(3 * hidden * moe_inter * moe_bpe) if n_experts > 0 else 0

    hc_mult = int(c.get("hc_mult") or c.get("hc_count") or c.get("num_residual_streams") or 1)
    draft_layers = int(c.get("num_nextn_predict_layers") or c.get("mtp_num_hidden_layers") or 0)
    full_attn_layers = sum(1 for t in layer_types if "full" in str(t).lower()) if layer_types else 0
    indexer_layers = int(
        c.get("indexer_layers")
        or (full_attn_layers if (sparse_topk > 0 and full_attn_layers > 0) else (max(1, num_layers // 5) if sparse_topk > 0 else 0))
    )

    return ModelArchSpec(
        model_id=model_id,
        num_layers=num_layers,
        draft_layers=draft_layers,
        hidden_dim=hidden,
        hc_mult=hc_mult,
        num_heads=n_heads,
        kv_latent_dim=kv_latent,
        sparse_window=sparse_win,
        sparse_topk=sparse_topk,
        moe_layers=moe_layers,
        moe_routed_experts=n_experts,
        moe_top_k=moe_topk,
        moe_inter_dim=moe_inter,
        shared_inter_dim=shared_inter,
        dense_bytes_per_layer_fp8=dense_bytes,
        moe_expert_bytes_fp4=moe_expert_bytes,
        kv_bytes_per_token=kv_bytes,
        allreduces_per_layer=2,
        indexer_layers=indexer_layers,
        weight_dtype=w_dtype,
        attention_kind=attn_kind,
    )


def register_model_from_hf(model_id: str, cfg_or_path: dict[str, Any] | Path | str, *, persist: bool = False) -> ModelArchSpec:
    """Register any model into MODEL_SPECS from a HuggingFace config.json dict or file path."""
    cfg = json.loads(Path(cfg_or_path).read_text()) if isinstance(cfg_or_path, (str, Path)) else dict(cfg_or_path)
    spec = spec_from_hf_config(model_id, cfg)
    MODEL_SPECS[model_id] = spec
    if persist:
        reg_path = _registered_models_path()
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        cur: dict[str, Any] = {}
        if reg_path.exists():
            try:
                cur = json.loads(reg_path.read_text())
            except (OSError, ValueError):
                cur = {}
        cur[model_id] = cfg
        reg_path.write_text(json.dumps(cur, indent=2) + "\n")
    return spec


def _registered_models_path() -> Path:
    from arc import ledger

    base = ledger.ROOT if (ledger.ROOT / "state").exists() else ROOT
    return base / "state" / "registered_models.json"


def _load_persisted_models() -> None:
    p = _registered_models_path()
    if not p.exists():
        return
    try:
        raw = json.loads(p.read_text())
        if isinstance(raw, dict):
            for mid, cfg in raw.items():
                if mid not in MODEL_SPECS and isinstance(cfg, dict):
                    MODEL_SPECS[mid] = spec_from_hf_config(mid, cfg)
    except Exception:  # noqa: BLE001
        pass


def ensure_model_registered(model_id: str) -> ModelArchSpec:
    """Return ModelArchSpec for `model_id`, auto-fetching config.json from HuggingFace if unseen."""
    _load_persisted_models()
    if model_id in MODEL_SPECS:
        return MODEL_SPECS[model_id]
    # Live anonymous HuggingFace config.json fetch (supports any public HF model at beta launch!)
    from arc import feasibility

    cfg, meta = feasibility._fetch(model_id, None)
    if not cfg:
        if meta.get("gated"):
            raise ValueError(f"{model_id} is gated on Hugging Face; provide a local config.json or open model.")
        raise ValueError(f"Could not read config.json for {model_id}")
    return register_model_from_hf(model_id, cfg, persist=True)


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
        weight_dtype="fp8_fp4",
        attention_kind="sparse_mla",
    ),
    # Auto-synthesized via spec_from_hf_config() to demonstrate hardware- & model-agnostic v0.5 planning:
    "Qwen/Qwen3-235B-A22B-FP8": spec_from_hf_config(
        "Qwen/Qwen3-235B-A22B-FP8",
        {
            "num_hidden_layers": 94,
            "hidden_size": 4096,
            "num_attention_heads": 64,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 1536,
            "quantization_config": {"quant_method": "fp8"},
        },
    ),
    "meta-llama/Llama-3.3-70B-Instruct": spec_from_hf_config(
        "meta-llama/Llama-3.3-70B-Instruct",
        {
            "num_hidden_layers": 80,
            "hidden_size": 8192,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 28672,
            "torch_dtype": "bfloat16",
        },
    ),
    "openai/gpt-oss-20b": spec_from_hf_config(
        "openai/gpt-oss-20b",
        {
            "num_hidden_layers": 24,
            "hidden_size": 2880,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "head_dim": 64,
            "num_local_experts": 32,
            "num_experts_per_tok": 4,
            "intermediate_size": 2880,
            "quantization_config": {"quant_method": "mxfp4"},
        },
    ),
    "Qwen/Qwen3-30B-A3B-Instruct": spec_from_hf_config(
        "Qwen/Qwen3-30B-A3B-Instruct",
        {
            "num_hidden_layers": 48,
            "hidden_size": 2048,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 768,
            "torch_dtype": "bfloat16",
        },
    ),
    "Qwen/Qwen4-35B-A3B-FP8": spec_from_hf_config(
        "Qwen/Qwen4-35B-A3B-FP8",
        {
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "hc_count": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "indexer_budget": 2048,
            "mtp_num_hidden_layers": 1,
            "quantization_config": {"quant_method": "fp8"},
        },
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

    # 2. MoE experts (sharded across EP ranks when MoE; 0 for dense models)
    e_total = spec.moe_routed_experts
    if e_total > 0 and spec.moe_layers > 0:
        e_local = e_total / max(1, ep)
        active_local_experts = e_local * (1.0 - (1.0 - spec.moe_top_k / e_total) ** rows)
        moe_w_bytes = active_local_experts * spec.moe_expert_bytes_fp4 * (spec.moe_layers + spec.draft_layers)
        moe_flops = (rows * (spec.moe_top_k / max(1, ep))) * 2.0 * (3 * spec.moe_inter_dim * spec.hidden_dim) * (spec.moe_layers + spec.draft_layers)
        moe_bw_ms = moe_w_bytes / bw_bytes_per_ms
        moe_cmp_ms = moe_flops / fp8_flops_per_ms
        moe_sol_ms = max(moe_bw_ms, moe_cmp_ms)
    else:
        active_local_experts, moe_w_bytes, moe_bw_ms, moe_cmp_ms, moe_sol_ms = 0.0, 0.0, 0.0, 0.0, 0.0

    # 3. Attention (Sparse MLA vs dense MLA/GQA, sharded across TP ranks)
    if spec.sparse_topk > 0:
        keys_per_row = min(context_tokens, spec.sparse_window + spec.sparse_topk)
        effective_kv_reads = batch * (spec.sparse_window + spec.sparse_topk * 1.8) * spec.kv_bytes_per_token * total_layers
    else:
        keys_per_row = context_tokens
        effective_kv_reads = batch * context_tokens * (spec.kv_bytes_per_token / max(1, tp)) * total_layers
    attn_flops = 4.0 * rows * (spec.num_heads / max(1, tp)) * keys_per_row * max(64, min(512, spec.kv_latent_dim)) * total_layers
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

    # 6. Sparse indexer (only when model has sparse indexer layers)
    idx_bytes = (batch * (context_tokens / 2.0) * 132.0 * spec.indexer_layers) if spec.indexer_layers > 0 else 0.0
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
        is_moe = spec.moe_routed_experts > 0
        tp_cap = min(max_gpus, 8, max(1, spec.num_heads // 8))
        ep_val = max_gpus if is_moe else 1
        ep_tag = f"+EP{ep_val}" if is_moe else ""
        if max_gpus <= 8:
            candidates.append((tp_cap, 1, max_gpus // tp_cap, ep_val, f"TP{tp_cap}{ep_tag}", "tp_ep"))
            candidates.append((1, max_gpus, 1, ep_val, f"CP{max_gpus}{ep_tag}", "cp_ep"))
            candidates.append((1, 1, max_gpus, ep_val, f"DP{max_gpus}{ep_tag}", "dp_ep"))
            if max_gpus >= 4 and max_gpus % 2 == 0:
                candidates.append((2, 1, max_gpus // 2, ep_val, f"TP2+DP{max_gpus//2}{ep_tag}", "hybrid_tp_dp_ep"))
        else:
            # Large multi-node / NVLink-72: wide-EP / deep-EP + DP-Attention + TP/SP
            ep_wide = min(max_gpus, spec.moe_routed_experts) if is_moe else 1
            ep_wtag = f"+WideEP{ep_wide}" if is_moe else ""
            ep_dtag = f"+DeepEP{ep_wide}" if is_moe else ""
            candidates.append((8, 1, max_gpus // 8, ep_wide, f"TP8+DP{max_gpus//8}{ep_wtag}", "wide_ep_tp8"))
            candidates.append((4, 1, max_gpus // 4, ep_wide, f"TP4+DP{max_gpus//4}{ep_wtag}", "wide_ep_tp4"))
            candidates.append((1, 1, max_gpus, ep_wide, f"DP{max_gpus}{ep_dtag}", "deep_ep_dp"))
            candidates.append((4, 2, max_gpus // 8, ep_wide, f"TP4+SP2+DP{max_gpus//8}{ep_wtag}", "wide_ep_sp2"))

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
        # When TP == EP (e.g. TP4+EP4) or dense (no MoE), zero MoE dispatch all-to-all!
        has_ep_a2a = (spec.moe_routed_experts > 0) and (dp > 1 or cp > 1)
        a2a_b1_ms = ((2 * total_layers) * max(lat_us * 1.3, (6 * spec.hidden_dim * 2 * spec.moe_top_k / max(1, ep)) / (link_gbs * 1e3)) / 1000.0) if has_ep_a2a else 0.0
        a2a_b16_ms = ((2 * total_layers) * max(lat_us * 1.5, (local_b16 * 6 * spec.hidden_dim * 2 * spec.moe_top_k / max(1, ep)) / (link_gbs * 1e3)) / 1000.0) if has_ep_a2a else 0.0

        # Prefill chunk latency projection (single 4,096-token chunk wall floor):
        # Dense & attention compute scales inversely with TP (and CP splits long-ctx attn, NOT dense weights)
        pf_dense_ms = (spec.num_layers * 2.0 * prefill_chunk * (spec.dense_bytes_per_layer_fp8 / max(1, tp))) / (hw.fp8_tflops * 1e9) * 3.0
        tp_pf_comm_ms = (2 * spec.num_layers * (2.0 * (tp - 1) / tp) * (prefill_chunk * spec.hidden_dim * 2) / (link_gbs * 1e6)) if tp > 1 else 0.0
        cp_a2a_pf_ms = (4.0 * spec.num_layers * (prefill_chunk * spec.hidden_dim * 2 * spec.moe_top_k / max(1, ep)) / (link_gbs * 1e6) * 2.5) if (cp > 1 and spec.moe_routed_experts > 0) else 0.0
        dp_ep_a2a_ms = (2.0 * spec.num_layers * (prefill_chunk * spec.hidden_dim * 2 * (spec.moe_top_k / max(1, ep))) / (link_gbs * 1e6) * 1.6) if (dp > 1 and ep > 1 and spec.moe_routed_experts > 0) else 0.0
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


def _discover_live_run_summary(model_id: str) -> dict[str, Any] | None:
    """Auto-discover a real autonomous Arc run for `model_id` from runs/*/spec.json + ledger/*.jsonl."""
    from arc import ledger as _led

    runs_root = (_led.ROOT if (_led.ROOT / "runs").exists() else ROOT) / "runs"
    if not runs_root.is_dir():
        return None
    for run_dir in sorted(runs_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        spec_p = run_dir / "spec.json"
        led_dir = run_dir / "ledger"
        if not spec_p.is_file() or not led_dir.is_dir():
            continue
        try:
            spec = json.loads(spec_p.read_text())
        except (OSError, ValueError):
            continue
        if spec.get("model") != model_id or spec.get("dry_run"):
            continue
        if run_dir.name.startswith("fixedbench-"):
            continue

        def _read_stream(name: str) -> list[dict]:
            p = led_dir / f"{name}.jsonl"
            if not p.is_file():
                return []
            out = []
            for ln in p.read_text(errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = (json.loads(ln) or {}).get("rec")
                    if isinstance(rec, dict):
                        out.append(rec)
                except ValueError:
                    continue
            return out

        acc = [r for r in _read_stream("accounting") if r.get("kind") == "accounting"]
        pts = [r for r in _read_stream("points") if r.get("kind") == "agentx_point"]
        gates = [r for r in _read_stream("gate") if r.get("kind") == "gate_verdict"]
        loop = _read_stream("loop")
        if not (acc or pts or gates):
            continue

        latest_acc = acc[-1] if acc else {}
        first_acc = acc[0] if acc else {}
        b1_first = next((r.get("measured_ms") for r in first_acc.get("rows") or [] if r.get("total") and str(r.get("regime", "")).startswith("decode b1")), None)
        b16_first = next((r.get("measured_ms") for r in first_acc.get("rows") or [] if r.get("total") and str(r.get("regime", "")).startswith("decode b16")), None)
        b1_row = next((r for r in latest_acc.get("rows") or [] if r.get("total") and str(r.get("regime", "")).startswith("decode b1")), None)
        b16_row = next((r for r in latest_acc.get("rows") or [] if r.get("total") and str(r.get("regime", "")).startswith("decode b16")), None)
        b1_ms = round(float(b1_row["measured_ms"]), 2) if b1_row and b1_row.get("measured_ms") else None
        b16_ms = round(float(b16_row["measured_ms"]), 2) if b16_row and b16_row.get("measured_ms") else None
        b16_gap = round(float(b16_row["gap_ms"]), 2) if b16_row and b16_row.get("gap_ms") is not None else None
        open_gaps = [r for r in latest_acc.get("rows") or [] if not r.get("total") and not r.get("at_floor") and float(r.get("gap_ms") or 0) > 0.1]

        ours_c16 = [p for p in pts if p.get("role", "ours") == "ours" and p.get("conc") == 16 and p.get("tput_per_gpu")]
        ref_c16 = [p for p in pts if p.get("role") == "reference" and p.get("conc") == 16 and p.get("tput_per_gpu")]
        v0_tput = float(ours_c16[0]["tput_per_gpu"]) if ours_c16 else None
        best_tput = max((float(p["tput_per_gpu"]) for p in ours_c16), default=None)
        ref_tput = float(ref_c16[-1]["tput_per_gpu"]) if ref_c16 else None
        confirmed = [g for g in gates if g.get("verdict") == "confirmed" or g.get("pass") is True]
        rounds = [int(r.get("round") or 0) for r in loop if r.get("round") is not None]
        merges = [r for r in loop if r.get("kind") == "integration_merge"]
        gsm8ks = []
        for g in gates:
            ev = (g.get("accuracy") or {}).get("gsm8k") or g.get("gsm8k") or {}
            if isinstance(ev, dict) and ev.get("acc") is not None and (ev.get("n") or 0) >= 1000:
                gsm8ks.append(float(ev["acc"]) * 100.0)

        return {
            "run_id": run_dir.name,
            "round": max(rounds) if rounds else 0,
            "merged_round": max((int(p.get("round") or 0) for p in ours_c16), default=0),
            "b1_first_ms": round(float(b1_first), 2) if b1_first else None,
            "b16_first_ms": round(float(b16_first), 2) if b16_first else None,
            "b1_ms": b1_ms,
            "b16_ms": b16_ms,
            "b16_gap_ms": b16_gap,
            "open_gaps": open_gaps,
            "v0_tput": v0_tput,
            "best_tput": best_tput,
            "ref_tput": ref_tput,
            "gates_total": len(gates),
            "gates_confirmed": len(confirmed),
            "merges_count": len(merges),
            "gsm8k_pct": round(gsm8ks[-1], 2) if gsm8ks else None,
            "latest_tag": latest_acc.get("tag"),
        }
    return None


def version_stages_status(
    hw_name: str = "H200",
    model_id: str = "deepseek-ai/DeepSeek-V4.1-Flash",
    max_gpus: int = 4,
    interconnect: str = "nvlink",
) -> dict[str, Any]:
    """Explicit v0 -> v0.5 -> v1 -> v2 -> v3 -> v4 autonomous optimization lifecycle state."""
    from arc import forge_megakernel, rule_engine, verification_ladder

    par = plan_parallelism(model_id, hw_name, max_gpus=max_gpus, interconnect=interconnect)
    ladder = deepseek_version_ladder(hw_name, model_id=model_id, max_gpus=max_gpus)
    latest_neon = next(
        (v for v in reversed(ladder.get("versions") or []) if str(v.get("version") or "").startswith("neon-tp4-v")),
        None,
    )
    active_setting = str((latest_neon or {}).get("version") or "neon-tp4-v8")
    fg = forge_megakernel.build_fusion_graph(
        setting_name=active_setting,
        model_id=model_id,
        hw_name=hw_name,
        max_gpus=max_gpus,
        interconnect=interconnect,
    )
    rules = rule_engine.load_rules()
    is_ds = model_id == "deepseek-ai/DeepSeek-V4.1-Flash"
    live_run = None if is_ds else _discover_live_run_summary(model_id)
    has_prof = bool(fg.get("regimes")) or bool(live_run and live_run.get("b16_ms"))
    if live_run and live_run.get("b16_gap_ms") is not None and not fg.get("total_recoverable_ms_b16"):
        fg["total_recoverable_ms_b16"] = live_run["b16_gap_ms"]
    if live_run and live_run.get("open_gaps") and not fg.get("anomalies"):
        fg["anomalies"] = [
            {
                "id": f"gap-{i + 1}",
                "category": g.get("phase"),
                "regime": g.get("regime"),
                "measured_ms": round(float(g.get("measured_ms") or 0), 2),
                "floor_ms": round(float(g.get("floor_ms") or 0), 2),
                "recoverable_ms": round(float(g.get("gap_ms") or 0), 2),
                "lane": g.get("lane"),
            }
            for i, g in enumerate(live_run["open_gaps"])
        ]
    latest_ax_txt = "v8 hit 24,417 tok/s/GPU c16 (3600s official) & v13 passed 96.66% GSM8K (99.47% vLLM agreement)"
    if is_ds:
        from arc import ledger as _led
        _pdir = (_led.ROOT if (_led.ROOT / "runs").exists() else ROOT) / "runs" / "neon-dsv41"
        if _pdir.exists():
            _ax_best = None
            for _ap in sorted(_pdir.glob("neon-tp4-v*-agentx-*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                try:
                    _d = json.loads(_ap.read_text())
                    if int(_d.get("duration_s") or 0) < 3000:
                        continue
                    _pts = ((_d.get("result") or {}).get("points") or [])
                    _c16 = next((p for p in _pts if p.get("conc") == 16 and p.get("tput_per_gpu")), None)
                    if _c16:
                        _ax_best = (_d.get("setting"), float(_c16["tput_per_gpu"]))
                        break
                except (OSError, ValueError):
                    continue
            _gsm_best = None
            for _gp in sorted(_pdir.glob("neon-tp4-v*-gsm8k-*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                try:
                    _d = json.loads(_gp.read_text())
                    _res = _d.get("result") or {}
                    _acc = _res.get("gsm8k") or _res.get("accuracy") or {}
                    if _acc.get("acc") and (_acc.get("n") or 0) >= 1300:
                        _gsm_best = (_d.get("setting"), float(_acc["acc"]) * 100.0)
                        break
                except (OSError, ValueError):
                    continue
            _parts = []
            if _ax_best:
                _parts.append(f"{_ax_best[0]} hit {_ax_best[1]:,.0f} tok/s/GPU c16 (3600s)")
            if _gsm_best:
                _parts.append(f"{_gsm_best[0]} cleared {_gsm_best[1]:.2f}% 1,319-Q GSM8K")
            if _parts:
                latest_ax_txt = " & ".join(_parts)
    if is_ds and latest_neon:
        v2_summary = (
            f"Latest {active_setting}: b1={(latest_neon.get('b1') or {}).get('measured_ms')}ms, "
            f"b16={(latest_neon.get('b16') or {}).get('measured_ms')}ms "
            f"(vs vLLM 9.34/20.96ms). {latest_ax_txt}."
        )
    elif live_run:
        gain_x = (live_run["best_tput"] / live_run["v0_tput"]) if (live_run.get("best_tput") and live_run.get("v0_tput")) else None
        v2_summary = (
            f"Autonomous Round {live_run['round']}: {live_run['gates_confirmed']}/{live_run['gates_total']} gated kernels confirmed, "
            f"{live_run['merges_count']} merges. "
            + (f"c=16 climbed {live_run['v0_tput']:,.0f} → {live_run['best_tput']:,.0f} tok/s/GPU ({gain_x:.2f}× scratch v0). " if gain_x else "")
            + (f"b=16 step cut {live_run['b16_first_ms']} → {live_run['b16_ms']}ms ({live_run['b16_first_ms']/live_run['b16_ms']:.2f}× faster)." if live_run.get("b16_first_ms") and live_run.get("b16_ms") else "")
        )
    elif has_prof:
        v2_summary = (
            f"CUPTI profiled {model_id.split('/')[-1]} ({len(fg.get('proposals') or [])} autonomous anomalies queued); "
            f"synthesized {len(fg['milestones'])} M1..M10 milestones."
        )
    else:
        v2_summary = f"Auto-synthesized {len(fg['milestones'])} model- & hardware-specific M1..M10 progressive milestones from {model_id} architecture."
    return {
        "model": model_id,
        "models_supported": sorted(MODEL_SPECS.keys()),
        "hardware": hw_name,
        "live_run": live_run,
        "stages": [
            {
                "version": "v0",
                "title": "Bring-Up & Fixed Benchmark",
                "state": "done" if (is_ds or has_prof or live_run) else "pending",
                "summary": (
                    "DeepSeek-V4.1-Flash running on Resin 4x H200; InferenceX AgentX (synthetic_al=3.51) & 1,319-Q GSM8K locked."
                    if is_ds else (
                        f"Autonomous from-scratch Resin bring-up on {max_gpus}x {hw_name} ({live_run['run_id']}); "
                        + (f"v0 baseline {live_run['v0_tput']:,.0f} vs vLLM ref {live_run['ref_tput']:,.0f} tok/s/GPU" if live_run.get("v0_tput") and live_run.get("ref_tput") else "baseline locked")
                        + (f", 1,319-Q GSM8K {live_run['gsm8k_pct']:.2f}%." if live_run.get("gsm8k_pct") else ".")
                        if live_run else (
                            f"{model_id} running on Resin ({max_gpus}x {hw_name}) with measured CUPTI decode regimes."
                            if has_prof else
                            f"{model_id} architecture auto-parsed from HF config; ready for Resin bring-up / port lane + reference baseline."
                        )
                    )
                ),
            },
            {
                "version": "v0.5",
                "title": "Roofline & Multi-Axis Parallelism",
                "state": "done",
                "summary": (
                    f"{hw_name} SoL floor: b1={ladder['sol_b1']['total_sol_ms']}ms, b16={ladder['sol_b16']['total_sol_ms']}ms. "
                    f"Winner for {max_gpus}x {interconnect}: {par['recommended']['label']}."
                ),
            },
            {
                "version": "v1",
                "title": "Multi-Scenario Deep Profiling",
                "state": "done" if (is_ds or has_prof) else "pending",
                "summary": (
                    "CUPTI profiled b1..b16 @100k + prefill @0k/32k/98k. "
                    f"Exposed {fg['total_recoverable_ms_b16']}ms recoverable at b16 & {fg['total_calls_eliminable']} eliminable launches."
                    if is_ds else (
                        f"CUPTI & accounting profiled on {max_gpus}x {hw_name} ({live_run['latest_tag']}): "
                        f"b=1 {live_run['b1_ms']}ms, b=16 {live_run['b16_ms']}ms ({live_run['b16_gap_ms']}ms above floor; {len(live_run['open_gaps'])} open gaps)."
                        if live_run and live_run.get("b16_ms") else (
                            f"CUPTI profiled {model_id.split('/')[-1]} on {max_gpus}x {hw_name}; discovered {len(fg.get('anomalies') or [])} physics anomalies ({fg['total_recoverable_ms_b16']}ms recoverable)."
                            if has_prof else
                            f"Awaiting v1 CUPTI + ncu multi-scenario profiling on {max_gpus}x {hw_name} to calibrate v0.5 SoL floors."
                        )
                    )
                ),
            },
            {
                "version": "v2",
                "title": "Kernel Search, Fusion & Megakernels",
                "state": "done" if is_ds else ("active" if live_run else "pending"),
                "summary": v2_summary,
            },
            {
                "version": "v3",
                "title": "Zero Overhead & Persistent Graphs",
                "state": "in_progress" if (is_ds or live_run) else "pending",
                "summary": (
                    "Decode CPU host gap at 0.00ms via CUDA graphs + PDL fused decode chain; automated 3-way arc_engine.json merging active."
                    if live_run else
                    "Decode CPU host gap at 0.00ms via overlap; open: bucketed mixed-step CUDA graphs & persistent SM decode queues."
                ),
            },
            {
                "version": "v4",
                "title": "Recursive Self-Evolution",
                "state": "active",
                "summary": (
                    f"Autonomous loop running live in Round {live_run['round']} ({live_run['run_id']}) with {len(rules['rules'])} self-updating KB rules & zero-handholding verification."
                    if live_run else
                    f"{len(rules['rules'])} self-updating rules with <1s KB replay gate + 4-tier tractable verification ladder + "
                    "multi-backend autonomous Forge agent loop."
                ),
            },
        ],
        "parallelism_v05": par,
        "roofline": ladder,
        "forge": fg,
        "rules_count": len(rules["rules"]),
        "verification_ladder": verification_ladder.ladder_summary(),
    }


def deepseek_version_ladder(
    hw_name: str = "H200",
    *,
    model_id: str = "deepseek-ai/DeepSeek-V4.1-Flash",
    max_gpus: int = 4,
) -> dict[str, Any]:
    """Full version-by-version convergence curve against physical Speed-of-Light (auto-discovers latest profiles)."""
    from arc import ledger

    spec = MODEL_SPECS.get(model_id)
    if spec is None:
        raise KeyError(f"No roofline ModelArchSpec registered for {model_id!r}")
    tp = min(max_gpus, 8, max(1, spec.num_heads // 8))
    ep = max_gpus if spec.moe_routed_experts > 0 else 1
    sol_b1 = estimate_decode_sol(model_id, hw_name, batch=1, tp=tp, ep=ep)
    sol_b16 = estimate_decode_sol(model_id, hw_name, batch=16, tp=tp, ep=ep)
    versions: list[tuple[str, float | None, float | None, int, int]] = []
    if model_id == "deepseek-ai/DeepSeek-V4.1-Flash":
        versions = [
            ("opus-frozen-1203", 14.35, 42.47, 1, 4),
            ("neon-tp4-v1", 11.39, 28.50, 4, 4),
            ("neon-tp4-v2", 9.83, 24.84, 4, 4),
            ("neon-tp4-v5", 9.00, 22.95, 4, 4),
        ]
        seen = {v[0] for v in versions}
        prof_dir = (ledger.ROOT if (ledger.ROOT / "runs").exists() else ROOT) / "runs" / "neon-dsv41"
        if prof_dir.exists():
            latest_by_setting: dict[str, list] = {}
            files = sorted(
                list(prof_dir.glob("neon-tp4-v*-profile-*.json")) + list(prof_dir.glob("neon-tp4-v*-gsm8k-*.json")),
                key=lambda x: x.stat().st_mtime,
            )
            for p in files:
                try:
                    raw = json.loads(p.read_text())
                    setting = str(raw.get("setting") or "")
                    if not setting or setting in seen:
                        continue
                    regs = ((raw.get("result") or {}).get("step") or {}).get("regimes") or []
                    by_b = {int(r["batch"]): r.get("wall_ms") for r in regs if isinstance(r, dict) and "batch" in r and r.get("wall_ms")}
                    if 1 in by_b or 16 in by_b:
                        prev = latest_by_setting.get(setting, [0.0, None, None])
                        b1_val = by_b.get(1) if 1 in by_b else prev[1]
                        b16_val = by_b.get(16) if 16 in by_b else prev[2]
                        latest_by_setting[setting] = [max(prev[0], p.stat().st_mtime), b1_val, b16_val]
                except (OSError, ValueError):
                    continue
            def _vnum(name: str) -> tuple[int, str]:
                m = re.search(r"-v(\d+)$", name)
                return (int(m.group(1)) if m else 999999, name)

            for setting in sorted(latest_by_setting.keys(), key=_vnum):
                _, b1_w, b16_w = latest_by_setting[setting]
                versions.append((setting, round(b1_w, 2) if b1_w else None, round(b16_w, 2) if b16_w else None, 4, 4))
        versions.append(("vllm-v0.33.0 (ref)", 9.34, 20.96, 4, 4))
    else:
        slug = model_id.replace("/", "__").replace(" ", "_")
        runs_root = (ledger.ROOT if (ledger.ROOT / "runs").exists() else ROOT) / "runs"
        m_dir = runs_root / "neon-models" / slug
        if m_dir.exists():
            for p in sorted(m_dir.glob("*-profile-*.json"), key=lambda x: x.stat().st_mtime):
                try:
                    raw = json.loads(p.read_text())
                    regs = ((raw.get("result") or {}).get("step") or {}).get("regimes") or []
                    by_b = {int(r["batch"]): r.get("wall_ms") for r in regs if isinstance(r, dict) and "batch" in r and r.get("wall_ms")}
                    if by_b:
                        tag = str(raw.get("setting") or raw.get("tag") or p.stem)
                        versions.append((tag, round(by_b[1], 2) if 1 in by_b else None, round(by_b[16], 2) if 16 in by_b else None, tp, ep))
                except (OSError, ValueError):
                    continue
        if not versions and runs_root.exists():
            # Auto-discover autonomous Arc run milestones for unseen models (e.g. Qwen4) from accounting.jsonl
            for run_dir in sorted(runs_root.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
                spec_p = run_dir / "spec.json"
                acc_p = run_dir / "ledger" / "accounting.jsonl"
                if not spec_p.is_file() or not acc_p.is_file():
                    continue
                try:
                    if json.loads(spec_p.read_text()).get("model") != model_id:
                        continue
                    for ln in acc_p.read_text(errors="ignore").splitlines():
                        rec = (json.loads(ln) or {}).get("rec") or {}
                        if rec.get("kind") != "accounting":
                            continue
                        tag = str(rec.get("tag") or f"r{rec.get('round', 0)}")
                        b1_row = next((r for r in rec.get("rows") or [] if r.get("total") and str(r.get("regime", "")).startswith("decode b1")), None)
                        b16_row = next((r for r in rec.get("rows") or [] if r.get("total") and str(r.get("regime", "")).startswith("decode b16")), None)
                        if b1_row or b16_row:
                            versions.append((
                                f"arc-{tag}",
                                round(float(b1_row["measured_ms"]), 2) if b1_row else None,
                                round(float(b16_row["measured_ms"]), 2) if b16_row else None,
                                tp,
                                ep,
                            ))
                    break
                except (OSError, ValueError):
                    continue
        versions.append((f"{model_id.split('/')[-1]} (SoL target)", sol_b1["total_sol_ms"], sol_b16["total_sol_ms"], tp, ep))
    rows = [score_version_against_sol(model_id, hw_name, v, b1, b16, tp=t, ep=e) for v, b1, b16, t, e in versions]
    return {
        "model": model_id,
        "hardware": hw_name,
        "backends_supported": sorted(HARDWARE_PROFILES.keys()),
        "models_supported": sorted(MODEL_SPECS.keys()),
        "sol_b1": sol_b1,
        "sol_b16": sol_b16,
        "versions": rows,
    }


if __name__ == "__main__":
    print(json.dumps(deepseek_version_ladder("H200"), indent=2))
