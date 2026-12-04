"""Phase 1, feasibility: will the model's weights and enough KV fit on the chosen hardware for the chosen workload?

Reads the model's config.json and safetensors sizes from Hugging Face (anonymously; a gated repo is reported as such,
never fetched with the user's token). Estimates per GPU:
  weights    on-disk safetensors bytes / count (tensor or expert parallel), minus tables a known port keeps on the host
  overhead   activations, CUDA graphs and workspaces: max(4 GB, 8% of memory)
  KV         (memory x gpu_memory_utilization - weights - overhead), divided by KV bytes per token
and refuses, with the numbers, when the weights don't fit or the KV can't hold one sequence at the workload's
context. Everything is an estimate from the config; the engine bring-up phase measures the real KV pool.
"""
from __future__ import annotations

import json
from pathlib import Path
import math
from typing import Any

from arc.spec import GPUS, RunSpec

GMU = 0.90  # gpu_memory_utilization the estimate assumes for the KV pool
AGENTX_PEAK_CTX = 262_144  # AgentX weka traces: median input 142k; peaks run past 200k
DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "fp8": 1, "float8_e4m3fn": 1}

# Ports whose memory layout we have measured; these override the generic estimate.
KNOWN = {
    "deepseek_v41": {
        "kv_bytes_per_token": 1584,  # effective long-context cost per token, Resin's slab geometry (docs/hopper_port_scope.md 3.3)
        "per_request_fixed_mb": 113.5,  # window + compressor ring buffers at prefill chunk 2048
        "host_tables": "engram",  # 202.8 GB of Engram tables live in pinned host memory on Hopper (lane A)
        "kv_sharding": "attention-DP: each GPU holds its own requests' KV",
        "note": "Compressed sparse KV (FP8 528-B window rows + FP4 288-B compressed rows); numbers from lane A's port.",
    },
}


def _fetch(model: str, revision: str | None) -> tuple[dict, dict]:
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

    api = HfApi()
    try:
        info = api.model_info(model, revision=revision, files_metadata=True, token=False)
    except RepositoryNotFoundError:
        raise LookupError(f"{model} was not found on Hugging Face (or it is private)")
    gated = bool(info.gated)
    files = [(s.rfilename, s.size or 0) for s in (info.siblings or [])]
    st = [(f, sz) for f, sz in files if f.endswith(".safetensors")]
    top = [(f, sz) for f, sz in st if "/" not in f]  # skip duplicate sets (original/, metal/) when top-level exists
    use = top or st
    meta = {"sha": info.sha, "gated": gated, "safetensors_files": len(use),
            "weights_bytes": sum(sz for _, sz in use), "pipeline_tag": getattr(info, "pipeline_tag", None)}
    if gated:
        return {}, meta
    try:
        cfg = json.load(open(hf_hub_download(model, "config.json", revision=revision, token=False)))
    except GatedRepoError:
        meta["gated"] = True
        return {}, meta
    return cfg, meta


def local_checkpoint(path: str) -> tuple[dict, dict]:
    """(config, meta) of a checkpoint folder on this machine (weights.path): its config.json and the size of its
    weight set (top-level safetensors when there are any, as for a Hugging Face repo)."""
    root = Path(path)
    cfg = json.loads((root / "config.json").read_text())
    st = sorted(p for p in root.rglob("*.safetensors") if p.is_file())
    use = [p for p in st if p.parent == root] or st
    return cfg, {"sha": None, "gated": False, "safetensors_files": len(use),
                 "weights_bytes": sum(p.stat().st_size for p in use), "pipeline_tag": None, "source": str(root)}


def _text(cfg: dict) -> dict:
    return cfg.get("text_config") or cfg.get("language_config") or cfg


def kv_estimate(cfg: dict) -> dict:
    """KV bytes per token (long context) and per sequence (fixed: sliding-window or linear-attention state)."""
    t = _text(cfg)
    mt = cfg.get("model_type") or t.get("model_type") or ""
    if mt in KNOWN:
        k = KNOWN[mt]
        return {"per_token": k["kv_bytes_per_token"], "per_seq_fixed": k["per_request_fixed_mb"] * 1e6,
                "kv_heads": None, "method": "measured layout (known port)", "approximate": False}
    layers = int(t.get("num_hidden_layers") or 0)
    heads = int(t.get("num_attention_heads") or 1)
    kvh = int(t.get("num_key_value_heads") or heads)
    hd = int(t.get("head_dim") or (int(t.get("hidden_size") or 0) // max(1, heads)))
    dtype = DTYPE_BYTES.get(str(t.get("torch_dtype") or t.get("dtype") or cfg.get("torch_dtype") or "bfloat16"), 2)
    types = t.get("layer_types") or []
    window = int(t.get("sliding_window") or 0)
    if t.get("kv_lora_rank"):  # MLA: one latent row per token per layer, shared by all heads
        row = (int(t["kv_lora_rank"]) + int(t.get("qk_rope_head_dim") or 64)) * dtype
        return {"per_token": layers * row, "per_seq_fixed": 0, "kv_heads": 1, "method": "MLA latent rows",
                "approximate": False}
    per_layer = 2 * kvh * hd * dtype
    full = sum(1 for x in types if x in ("full_attention", "attention", "global")) if types else layers
    swa = sum(1 for x in types if "sliding" in x) if types else 0
    if t.get("local_layer_ids") is not None:  # Inkling 2: local layers keep a window; a loop visits some layers again,
        # and every visit keeps its own cache (resin/models/inkling2/config.py layer_order)
        local, window = set(t["local_layer_ids"]), int(t.get("sliding_window_size") or window)
        loop = t.get("loop_config") or {}
        a, b, n = int(loop.get("core_start", 0)), int(loop.get("core_end", 0)), int(loop.get("num_passes", 1))
        visits = list(range(a)) + list(range(a, b)) * n + list(range(b, layers)) if loop else list(range(layers))
        full, swa = sum(1 for i in visits if i not in local), sum(1 for i in visits if i in local)
    lin = sum(1 for x in types if "linear" in x or "mamba" in x) if types else 0
    approximate = bool(lin) or not layers or not hd
    return {"per_token": full * per_layer, "per_seq_fixed": swa * window * per_layer, "kv_heads": kvh,
            "method": f"{full} full-attention layers x 2 x {kvh} KV heads x {hd} x {dtype} B"
                      + (f"; {swa} sliding-window layers ({window} tokens) as a fixed cost" if swa else "")
                      + (f"; {lin} linear-attention layers (constant state, not counted)" if lin else ""),
            "approximate": approximate}


def assess(spec: RunSpec, cfg: dict | None = None, meta: dict | None = None) -> dict:
    """The verdict and its numbers. `cfg`/`meta` are fetched when not given (tests and dry runs pass fixtures)."""
    out: dict[str, Any] = {"model": spec.model, "hardware": spec.hardware.model_dump(), "notes": []}
    gpu = GPUS[spec.hardware.gpu]
    n = spec.hardware.count
    out["usd_per_h"] = round(gpu["usd_per_h"] * n, 2)
    out["budget_hours"] = round(spec.budget_usd / out["usd_per_h"], 1)
    if cfg is None or meta is None:
        try:
            cfg, meta = _fetch(spec.model, spec.revision)
        except Exception as e:  # noqa: BLE001
            return {**out, "fits": False, "verdict": f"Can't read the model: {e}", "error": str(e)[:300]}
    out["revision"] = meta.get("sha")
    if meta.get("gated"):
        return {**out, "fits": False, "gated": True,
                "verdict": f"{spec.model} is gated on Hugging Face. Set weights.hf_token_secret to the name of a Modal "
                           f"secret holding your HF_TOKEN (the token stays in Modal), or weights.path to a copy of "
                           f"the checkpoint, or pick an open model."}
    t = _text(cfg)
    mt = cfg.get("model_type") or t.get("model_type") or "?"
    known = KNOWN.get(mt)
    wbytes = meta.get("weights_bytes") or 0
    host = 0.0
    if known and known.get("host_tables") == "engram" and t.get("engram_num_embeddings"):
        host = sum(t["engram_num_embeddings"]) * (int(t.get("engram_head_dim") or 256) + 8)
        out["notes"].append(f"Engram tables ({host / 1e9:.1f} GB) stay in pinned host memory, as in lane A's port.")
    gpu_w = max(0.0, wbytes - host)
    per_gpu_w = gpu_w / n
    mem = gpu["mem_gb"] * 1e9
    overhead = max(4e9, 0.08 * mem)
    kv_room = mem * GMU - per_gpu_w - overhead
    kv = kv_estimate(cfg)
    max_ctx = int(t.get("max_position_embeddings") or 0) or None
    w = spec.workload
    if w.kind == "agentx":
        need_ctx = min(max_ctx or AGENTX_PEAK_CTX, AGENTX_PEAK_CTX)
        if max_ctx and max_ctx < AGENTX_PEAK_CTX:
            out["notes"].append(f"Model context {max_ctx:,} is below AgentX peaks: the harness keeps only traces that "
                                f"fit (--max-context-length {max_ctx}), as InferenceX does.")
    elif w.kind == "fixed":
        need_ctx = (w.isl or 0) + (w.osl or 0)
    elif w.kind == "mix":
        need_ctx = max(b.isl + b.osl for b in w.lengths)
    elif (w.trace_stats or {}).get("max_request_tokens"):
        need_ctx = int(w.trace_stats["max_request_tokens"])  # the trace's longest request (rows with token counts)
    else:
        need_ctx = min(max_ctx or 32_768, 32_768)
    kvh = kv.get("kv_heads")
    shards = n if (kvh is None or kvh >= n) else kvh  # KV heads split across TP ranks; fewer heads replicate
    per_tok_gpu = kv["per_token"] / max(1, shards) if kv["per_token"] else 0
    tokens = int(kv_room / per_tok_gpu) if per_tok_gpu and kv_room > 0 else 0
    if known:  # attention-DP: each GPU's pool serves its own requests
        tokens = int(kv_room / kv["per_token"]) * n if kv_room > 0 else 0
    seq_cost = need_ctx * (kv["per_token"] / max(1, shards) if not known else kv["per_token"]) + kv["per_seq_fixed"]
    seqs = int((kv_room * (n if known else 1)) // seq_cost) if seq_cost > 0 and kv_room > 0 else 0
    out.update({
        "model_type": mt, "weights_gb": round(wbytes / 1e9, 2), "host_gb": round(host / 1e9, 1),
        "per_gpu_weights_gb": round(per_gpu_w / 1e9, 2), "overhead_gb": round(overhead / 1e9, 1),
        "gpu_mem_gb": gpu["mem_gb"], "kv_gb_per_gpu": round(max(0.0, kv_room) / 1e9, 1),
        "kv_bytes_per_token": int(kv["per_token"]), "kv_method": kv["method"], "kv_approximate": kv["approximate"],
        "max_context": max_ctx, "workload_context": need_ctx, "max_tokens_kv": tokens, "seqs_at_context": seqs,
        "active_params_note": _active(t),
    })
    if known:
        out["notes"].append(known["note"])
    if kv["approximate"]:
        out["notes"].append("KV estimate is approximate for this architecture; the bring-up phase measures it.")
    if w.kind in ("fixed", "mix", "trace") and max_ctx and need_ctx > max_ctx:
        what = "the trace's longest request" if w.kind == "trace" else "ISL+OSL"
        return {**out, "fits": False, "verdict": f"{what} = {need_ctx:,} tokens exceeds the model's context "
                                                 f"({max_ctx:,})."}
    if per_gpu_w + overhead > mem * GMU:
        best = _min_gpus(gpu_w, overhead, mem, spec.hardware.gpu)
        return {**out, "fits": False,
                "verdict": f"Doesn't fit: {per_gpu_w / 1e9:.0f} GB of weights per GPU plus ~{overhead / 1e9:.0f} GB "
                           f"overhead exceeds {GMU:.0%} of {gpu['mem_gb']} GB on {n}x {spec.hardware.gpu}."
                           + (f" It needs at least {best}x {spec.hardware.gpu}." if best else "")
                           + " The deployment planner (POST /v1/plan) shows the layouts that fit."}
    if seqs < 1:
        return {**out, "fits": False,
                "verdict": f"Weights fit, but the {kv_room / 1e9:.1f} GB left per GPU for KV can't hold one "
                           f"{need_ctx:,}-token sequence ({kv['per_token']:,} B/token)."}
    conc = max(w.conc)
    verdict = (f"Fits: {per_gpu_w / 1e9:.1f} GB weights per GPU, {kv_room / 1e9:.0f} GB left for KV "
               f"(~{tokens / 1e6:.2f}M tokens, {seqs} sequences at {need_ctx // 1000}k context). "
               f"${out['usd_per_h']:.2f}/h, so the budget buys ~" + (f"{out['budget_hours']} h" if out["budget_hours"] >= 1
                                                                    else f"{out['budget_hours'] * 60:.0f} min")
               + f" of this deployment.")
    if seqs < conc:
        out["notes"].append(f"Only {seqs} full-context sequences fit in KV at concurrency {conc}: expect preemption "
                            f"or prefix-cache eviction at the top of the curve (a scheduling/KV-tier lever).")
    return {**out, "fits": True, "verdict": verdict}


def _active(t: dict) -> str | None:
    e = t.get("num_local_experts") or t.get("n_routed_experts") or t.get("num_experts")
    k = t.get("num_experts_per_tok")
    return f"MoE: {k} of {e} experts per token" if e and k else None


def _min_gpus(gpu_w: float, overhead: float, mem: float, gpu: str) -> int | None:
    for n in range(1, 65):
        if gpu_w / n + overhead <= mem * GMU * 0.85:  # leave KV room too
            return n
    return None


def active_bytes_per_token(cfg: dict, weights_bytes: float) -> float:
    """Weight bytes a decode step reads at batch 1: dense bytes + k/E of the routed experts, split as time accounting
    splits them (arc.accounting.model_bytes)."""
    from arc.accounting import model_bytes
    t = _text(cfg)
    mb = model_bytes({"weights_gb": weights_bytes / 1e9}, t)
    e = t.get("num_local_experts") or t.get("n_routed_experts") or t.get("num_experts")
    k = t.get("num_experts_per_tok")
    return mb["dense"] + mb["routed"] * (k / e if e and k else 1.0)


if __name__ == "__main__":
    import sys

    s = RunSpec.model_validate(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {"model": "openai/gpt-oss-20b"})
    print(json.dumps(assess(s), indent=1))
