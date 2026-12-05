"""Autonomous multi-step systems diagnosis and self-learning for Arc Neon.

Encodes the deep systems-level reasoning that bridges microbenchmark/profile wins and live served
throughput/latency wins on AgentX (1..16 concurrent users):
  1. KV cache slab composition audit: detects when sliding-window / compressor rings pin >40% of the
     GPU KV pool and cause prefix evictions even above 90% hit rate; computes exact compressed-KV
     headroom gained by shrinking `chunk` and raising `gmu`.
  2. Pure-decode vs live-interactivity decomposition: separates genuine decode-step slowness from
     prefill-induced decode starvation (`mixed_steps=False` freezing decoders behind serial prefill
     chunks), and computes CUDA-graph FFN-bucket-aligned `prefill_budget_while_decoding`.
  3. Structural & multi-GPU communication audit: detects full-vocab TP draft collectives
     (`RESIN_M_FUSED_MARKOV`), built-but-off latency/overlap switches (`RESIN_M_PDL`,
     `RESIN_M_MOE_ORDERED`, `RESIN_M_PREFILL_KV_CACHE`, `RESIN_M_ENGRAM_PREFETCH`), CUDA-graph
     FFN bucket spillover, and MNNVL workspace overflow.
  4. Self-updating knowledge base: records verified before/after lever outcomes with reusable
     architecture feature tags into `state/kb.jsonl` so future models and runs inherit the priors.

CLI:
    python -m arc.neon_diag diagnose --model deepseek-ai/DeepSeek-V4.1-Flash [--setting neon-tp4-v2]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

from arc import ledger

# Standard Resin coordinated prefill_mixed FFN CUDA-graph token buckets (tensor_graphs.py).
FFN_GRAPH_BUCKETS = (128, 256, 384, 512, 640, 768, 896, 1024, 1536, 2048, 3072, 4096)
MNNVL_WORKSPACE_BYTES = 48 * 1024 * 1024

# Published InferenceX vLLM v0.33.0 4x H200 reference points for DeepSeek-V4.1-Flash (1..16 users).
PUBLISHED_VLLM_DSV41 = {
    1: {"tput_per_gpu": 5635.4, "p90_intvty": 312.5, "p50_intvty": 353.4, "p90_ttft": 0.561, "cache_hit_rate": 0.9815},
    2: {"tput_per_gpu": 5969.1, "p90_intvty": 268.1, "p50_intvty": 346.0, "p90_ttft": 0.576, "cache_hit_rate": 0.9742},
    4: {"tput_per_gpu": 8304.8, "p90_intvty": 243.9, "p50_intvty": 334.5, "p90_ttft": 0.567, "cache_hit_rate": 0.9775},
    8: {"tput_per_gpu": 14509.9, "p90_intvty": 182.2, "p50_intvty": 260.4, "p90_ttft": 0.551, "cache_hit_rate": 0.9760},
    16: {"tput_per_gpu": 26463.2, "p90_intvty": 114.3, "p50_intvty": 188.7, "p90_ttft": 0.726, "cache_hit_rate": 0.9738},
}


def _fnum(v) -> float | None:
    if v in (None, "", "NaN", "nan"):
        return None
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def parse_server_metrics_csv(path: Path) -> dict:
    """Parse AIPerf's server_metrics_export.csv into structured gauge/counter/histogram maps."""
    path = Path(path)
    if not path.is_file():
        return {}
    out: dict[str, list[dict]] = {}
    header: list[str] | None = None
    for row in csv.reader(ln for ln in path.read_text(errors="replace").splitlines() if not ln.startswith("#")):
        if not row:
            header = None
            continue
        if row[0] == "Endpoint":
            header = row
            continue
        if not header:
            continue
        rec = dict(zip(header, row))
        metric = rec.get("Metric")
        if not metric:
            continue
        # Only rank 0 (or unranked) avoids 4x double-counting per-rank mirrored metrics.
        rank = rec.get("rank", "")
        if rank not in ("", "0"):
            continue
        out.setdefault(metric, []).append(rec)
    return out


def extract_slab_stats(metrics: dict) -> dict | None:
    """Extract GPU KV pool capacity, sliding-window vs compressed-KV slabs, and evictions."""
    if not metrics:
        return None
    slabs_rows = metrics.get("resin:cache_slabs") or []
    group_rows = metrics.get("resin:cache_group_slabs") or []
    if not slabs_rows and not group_rows:
        return None

    by_state = {r.get("state"): r for r in slabs_rows}
    capacity = _fnum((by_state.get("capacity") or {}).get("max"))
    occupied_max = _fnum((by_state.get("occupied") or {}).get("max"))
    occupied_avg = _fnum((by_state.get("occupied") or {}).get("avg"))
    free_min = _fnum((by_state.get("free") or {}).get("min"))

    swa_peak = 0.0
    swa_avg = 0.0
    kv_peak = 0.0
    kv_avg = 0.0
    groups_detail = []
    for r in group_rows:
        pool = str(r.get("pool") or "")
        grp = str(r.get("group") or "")
        mx = _fnum(r.get("max")) or 0.0
        av = _fnum(r.get("avg")) or 0.0
        groups_detail.append({"group": grp, "pool": pool, "peak_slabs": round(mx, 1), "avg_slabs": round(av, 1)})
        if pool == "swa":
            swa_peak += mx
            swa_avg += av
        elif pool == "kv":
            kv_peak += mx
            kv_avg += av

    entries_rows = metrics.get("resin:prefix_cache_entries") or []
    entries_peak = _fnum((entries_rows[0] if entries_rows else {}).get("max"))
    entries_avg = _fnum((entries_rows[0] if entries_rows else {}).get("avg"))

    evict_rows = metrics.get("resin:prefix_cache_evictions") or []
    evictions = _fnum((evict_rows[0] if evict_rows else {}).get("total"))
    reclaim_rows = metrics.get("resin:prefix_cache_reclaimed_slabs") or []
    reclaimed_slabs = _fnum((reclaim_rows[0] if reclaim_rows else {}).get("total"))

    kv_tok_rows = [r for r in (metrics.get("resin:cache_group_tokens") or [])
                   if r.get("pool") == "kv" and r.get("state") == "occupied"]
    kv_tokens_peak = _fnum((kv_tok_rows[0] if kv_tok_rows else {}).get("max"))

    swa_share = (swa_peak / capacity) if (capacity and capacity > 0) else None
    kv_share = (kv_peak / capacity) if (capacity and capacity > 0) else None
    swa_per_entry = (swa_peak / entries_peak) if (entries_peak and entries_peak > 0) else None

    return {
        "capacity_slabs": int(round(capacity)) if capacity is not None else None,
        "occupied_peak_slabs": int(round(occupied_max)) if occupied_max is not None else None,
        "occupied_avg_slabs": round(occupied_avg, 1) if occupied_avg is not None else None,
        "free_min_slabs": int(round(free_min)) if free_min is not None else None,
        "swa_peak_slabs": int(round(swa_peak)),
        "swa_avg_slabs": round(swa_avg, 1),
        "kv_peak_slabs": int(round(kv_peak)),
        "kv_avg_slabs": round(kv_avg, 1),
        "swa_share_of_pool": round(swa_share, 3) if swa_share is not None else None,
        "kv_share_of_pool": round(kv_share, 3) if kv_share is not None else None,
        "prefix_entries_peak": int(round(entries_peak)) if entries_peak is not None else None,
        "prefix_entries_avg": round(entries_avg, 1) if entries_avg is not None else None,
        "swa_slabs_per_entry": round(swa_per_entry, 1) if swa_per_entry is not None else None,
        "kv_tokens_peak": int(round(kv_tokens_peak)) if kv_tokens_peak is not None else None,
        "evictions": int(round(evictions)) if evictions is not None else None,
        "reclaimed_slabs": int(round(reclaimed_slabs)) if reclaimed_slabs is not None else None,
        "groups": groups_detail,
    }


def extract_step_stats(metrics: dict) -> dict | None:
    """Extract forward execution times and CUDA-graph pass counts by phase."""
    if not metrics:
        return None
    fwd_rows = metrics.get("resin:forward_execution_seconds") or []
    graph_rows = metrics.get("resin:cuda_graph_passes") or []
    idle_rows = metrics.get("resin:scheduler_idle_seconds") or []
    fwd = {str(r.get("category") or ""): _fnum(r.get("total")) for r in fwd_rows}
    passes = {str(r.get("mode") or ""): _fnum(r.get("total")) for r in graph_rows}
    decode_s = fwd.get("decode")
    prefill_s = fwd.get("prefill")
    mixed_s = fwd.get("mixed")
    idle_s = _fnum((idle_rows[0] if idle_rows else {}).get("total"))
    prefill_passes = (passes.get("prefill_cuda_graph") or 0.0) + (passes.get("prefill_none") or 0.0)
    decode_passes = (passes.get("decode_cuda_graph") or 0.0) + (passes.get("decode_none") or 0.0)
    mixed_passes = (passes.get("mixed_cuda_graph") or 0.0) + (passes.get("mixed_none") or 0.0)
    mean_prefill_ms = (1000.0 * prefill_s / prefill_passes) if (prefill_s and prefill_passes > 0) else None
    mean_decode_ms = (1000.0 * decode_s / decode_passes) if (decode_s and decode_passes > 0) else None
    mean_mixed_ms = (1000.0 * mixed_s / mixed_passes) if (mixed_s and mixed_passes > 0) else None
    return {
        "decode_s": round(decode_s, 1) if decode_s is not None else None,
        "prefill_s": round(prefill_s, 1) if prefill_s is not None else None,
        "mixed_s": round(mixed_s, 1) if mixed_s is not None else None,
        "scheduler_idle_s": round(idle_s, 1) if idle_s is not None else None,
        "decode_passes": int(round(decode_passes)),
        "prefill_passes": int(round(prefill_passes)),
        "mixed_passes": int(round(mixed_passes)),
        "mean_decode_ms": round(mean_decode_ms, 2) if mean_decode_ms is not None else None,
        "mean_prefill_ms": round(mean_prefill_ms, 2) if mean_prefill_ms is not None else None,
        "mean_mixed_ms": round(mean_mixed_ms, 2) if mean_mixed_ms is not None else None,
    }


def best_mixed_prefill_budget(max_conc: int, draft_tokens: int, target_bucket: int = 1024) -> dict:
    """Compute the largest prefill_budget_while_decoding that fits inside a CUDA-graph FFN bucket."""
    verify_rows = max(1, int(max_conc)) * (max(0, int(draft_tokens)) + 1)
    # Round budget down to a multiple of 64 so chunk splits stay tidy.
    budget = max(128, ((target_bucket - verify_rows) // 64) * 64)
    total = budget + verify_rows
    bucket = next((b for b in FFN_GRAPH_BUCKETS if b >= total), FFN_GRAPH_BUCKETS[-1])
    return {
        "prefill_budget_while_decoding": budget,
        "verify_rows": verify_rows,
        "total_mixed_rows": total,
        "ffn_bucket": bucket,
        "padding_rows": bucket - total,
    }


def recommend_decode_turns(
    decode_ms: float | None,
    prefill_ms: float | None,
    target_p90_intvty: float | None,
    *,
    al: float = 3.51,
    min_turns: int = 6,
    max_turns: int = 12,
) -> dict:
    """Solve for the decode_turns ratio [N, true] needed to beat target p90 interactivity without mixed_steps."""
    dec = float(decode_ms) if (decode_ms and decode_ms > 0) else 18.0
    pre = float(prefill_ms) if (prefill_ms and prefill_ms > 0) else 145.0
    target = float(target_p90_intvty) if (target_p90_intvty and target_p90_intvty > 0) else 115.0
    target_step_ms = 1000.0 * max(1.0, float(al)) / target
    headroom_ms = target_step_ms - dec
    if headroom_ms <= 2.0:
        n_turns = max_turns
    else:
        n_turns = max(min_turns, min(max_turns, int(math.ceil(pre / headroom_ms))))
    eff_step_ms = dec + pre / n_turns
    proj_intvty = 1000.0 * max(1.0, float(al)) / eff_step_ms
    return {
        "decode_turns": [n_turns, True],
        "decode_ms_assumed": round(dec, 2),
        "prefill_ms_assumed": round(pre, 2),
        "projected_burst_step_ms": round(eff_step_ms, 2),
        "projected_burst_intvty": round(proj_intvty, 1),
    }


def analyze_trace_windows(jsonl_path: Path, *, gpus: int = 4, ramp_s: float = 300.0) -> dict | None:
    """Split a short AgentX preview trace into ramp-up (<=ramp_s) vs steady-state (>ramp_s) windows."""
    path = Path(jsonl_path)
    if not path.is_file():
        return None
    rows: list[dict] = []
    t0_ns: int | None = None
    try:
        with open(path, errors="replace") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                md = rec.get("metadata") or {}
                if md.get("benchmark_phase") != "profiling":
                    continue
                if md.get("was_cancelled") or md.get("context_overflow_skip"):
                    continue
                s_ns = md.get("request_start_ns")
                e_ns = md.get("request_end_ns")
                if not isinstance(s_ns, (int, float)) or not isinstance(e_ns, (int, float)):
                    continue
                if t0_ns is None or s_ns < t0_ns:
                    t0_ns = int(s_ns)
                m = rec.get("metrics") or {}
                gv = lambda k: _fnum((m.get(k) or {}).get("value"))  # noqa: E731
                rows.append({
                    "s_ns": int(s_ns),
                    "e_ns": int(e_ns),
                    "prompt": gv("usage_prompt_tokens") or gv("input_sequence_length") or 0.0,
                    "cached": gv("usage_prompt_cache_read_tokens") or gv("usage_cached_tokens") or 0.0,
                    "out": gv("output_sequence_length") or gv("usage_completion_tokens") or 0.0,
                    "ttft_ms": gv("time_to_first_token"),
                    "itl_ms": gv("inter_token_latency"),
                })
    except (OSError, ValueError):
        return None
    if len(rows) < 10 or t0_ns is None:
        return None

    total_span_s = max((r["e_ns"] for r in rows), default=t0_ns) - t0_ns
    total_span_s /= 1e9
    if total_span_s <= ramp_s + 60.0 or total_span_s >= 2400.0:
        return None

    ramp = [r for r in rows if (r["e_ns"] - t0_ns) / 1e9 <= ramp_s]
    steady = [r for r in rows if (r["e_ns"] - t0_ns) / 1e9 > ramp_s]
    if len(ramp) < 5 or len(steady) < 10:
        return None

    def _pct(vals: list[float], q: float) -> float | None:
        if not vals:
            return None
        sv = sorted(vals)
        idx = min(len(sv) - 1, max(0, int(round(q * (len(sv) - 1)))))
        return sv[idx]

    def _summarize(group: list[dict], lo_s: float, hi_s: float) -> dict:
        dur = max(1.0, hi_s - lo_s)
        tot_tok = sum(r["prompt"] + r["out"] for r in group)
        tot_prompt = sum(r["prompt"] for r in group)
        tot_cached = sum(r["cached"] for r in group)
        itls = [r["itl_ms"] for r in group if r["itl_ms"] and r["itl_ms"] > 0]
        ttfts = [r["ttft_ms"] / 1000.0 for r in group if r["ttft_ms"] is not None and r["ttft_ms"] >= 0]
        p50_itl = _pct(itls, 0.50)
        p90_itl = _pct(itls, 0.90)
        p90_ttft = _pct(ttfts, 0.90)
        return {
            "requests": len(group),
            "duration_s": round(dur, 1),
            "tput_per_gpu": round(tot_tok / dur / max(1, gpus), 1),
            "p50_intvty": round(1000.0 / p50_itl, 1) if p50_itl else None,
            "p90_intvty": round(1000.0 / p90_itl, 1) if p90_itl else None,
            "p90_ttft": round(p90_ttft, 3) if p90_ttft is not None else None,
            "cache_hit_rate": round(tot_cached / tot_prompt, 4) if tot_prompt > 0 else None,
        }

    ramp_sum = _summarize(ramp, 0.0, ramp_s)
    steady_sum = _summarize(steady, ramp_s, total_span_s)
    skew_x = round(steady_sum["tput_per_gpu"] / max(ramp_sum["tput_per_gpu"], 1.0), 2)
    return {
        "ramp_cutoff_s": ramp_s,
        "total_duration_s": round(total_span_s, 1),
        "ramp": ramp_sum,
        "steady_state": steady_sum,
        "steady_over_ramp_x": skew_x,
        "has_ramp_skew": skew_x >= 1.5,
    }


def _kb_lever_signals(model: str, root: Path) -> dict:
    """Query the Knowledge Base for verified rules and rejected levers matching this model family."""
    from arc.kb import store

    signals: dict = {
        "rejected_mixed_steps": None,
        "prefill_fixed_floor": None,
        "tp_blocks_host_tier": None,
    }
    try:
        kb_file = root / "state" / "kb.jsonl"
        recs = list(store.chain(kb_file)["records"]) if kb_file.is_file() else []
        findings = [store._from_dict(r) for r in recs]
    except Exception:  # noqa: BLE001
        return signals

    key = model.split("/")[-1].lower().split("-")[0]
    for f in reversed(findings):
        fam = str((f.scope or {}).get("family") or "").lower()
        if key and key not in fam and key not in f.id.lower() and not f.id.startswith("neon-"):
            continue
        struct = f.structured or {}
        rule = str(struct.get("neon_rule") or "")
        verdict = (f.effect or {}).get("verdict") if isinstance(f.effect, dict) else None
        if signals["rejected_mixed_steps"] is None and (
            rule == "mixed_steps_rejected"
            or (verdict == "rejected" and any("mixed" in lv for lv in (f.levers or [])) and "mixed_steps" in f.claim.lower())
        ):
            signals["rejected_mixed_steps"] = {
                "id": f.id,
                "claim": f.claim,
                "mean_mixed_ms": struct.get("mean_mixed_ms"),
            }
        if signals["prefill_fixed_floor"] is None and (
            rule == "prefill_fixed_floor"
            or ("fixed" in f.claim.lower() and "chunk" in f.claim.lower() and "prefill" in f.claim.lower())
        ):
            signals["prefill_fixed_floor"] = {
                "id": f.id,
                "claim": f.claim,
                "floor_ms": struct.get("floor_ms", 130.0),
                "min_chunk": int(struct.get("min_chunk") or 4096),
            }
        if signals["tp_blocks_host_tier"] is None and rule == "tp_blocks_host_tier":
            signals["tp_blocks_host_tier"] = {"id": f.id, "claim": f.claim}
    return signals


def audit_cache_slabs(
    slabs: dict | None,
    engine_cfg: dict,
    point: dict | None = None,
    ref_point: dict | None = None,
    *,
    steps: dict | None = None,
    kb_signals: dict | None = None,
) -> dict | None:
    """Detect sliding-window / compressor cache-slab bloat and compute exact KV headroom gain."""
    if not slabs:
        return None
    cap = slabs.get("capacity_slabs") or 0
    swa = slabs.get("swa_peak_slabs") or 0
    kv = slabs.get("kv_peak_slabs") or 0
    swa_share = slabs.get("swa_share_of_pool") or 0.0
    evictions = slabs.get("evictions") or 0
    hit = (point or {}).get("cache_hit_rate")
    ref_hit = (ref_point or {}).get("cache_hit_rate")
    hit_deficit = (ref_hit - hit) if (isinstance(hit, (int, float)) and isinstance(ref_hit, (int, float))) else 0.0

    chunk = int(engine_cfg.get("chunk") or 4096)
    gmu = float(engine_cfg.get("gmu") or 0.85)
    topo = engine_cfg.get("topology") or {}
    tp = int(topo.get("attn_tp") or 1)
    floor_info = (kb_signals or {}).get("prefill_fixed_floor")
    min_chunk = int(floor_info["min_chunk"]) if floor_info else None
    prefill_floor_known = bool(floor_info)

    # Check if chunk was shrunk below the prefill fixed-step floor (e.g. chunk=2048 doubling cold prompt latency).
    if prefill_floor_known and min_chunk and chunk < min_chunk:
        new_chunk = min_chunk
        new_gmu = max(gmu, 0.93)
        extra_slabs = int(round(cap * max(0.0, (new_gmu - gmu) / max(gmu - 0.55, 0.15))))
        return {
            "status": "bottleneck",
            "severity": "medium",
            "code": "prefill_chunk_floor_penalty",
            "title": f"Small prompt chunks ({chunk:,} tokens) double prompt-reading latency across the fixed per-step floor",
            "plain_summary": (
                f"Arc's Knowledge Base ({floor_info['id']}) records a ~{floor_info.get('floor_ms', 130):.0f} ms fixed "
                f"per-chunk prefill floor on this model. Cutting chunk size to {chunk:,} doubles the number of prefill "
                f"chunks on long prompts (~2× slower cold TTFT). Restore chunk={new_chunk:,} and expand GPU cache via "
                f"gmu={new_gmu:.2f} (~+{extra_slabs:,} slabs)."
            ),
            "slabs": slabs,
            "projection": {
                "current_chunk": chunk,
                "recommended_chunk": new_chunk,
                "current_gmu": gmu,
                "recommended_gmu": new_gmu,
                "kb_guided": True,
            },
            "lever": {
                "lever": f"Restore chunk={new_chunk:,} and raise GPU memory share to {new_gmu:.2f} (respects prefill fixed floor)",
                "lane": "sched",
                "phase": "prefill",
                "rule": f"chunk ({chunk}) < KB prefill fixed-floor minimum ({new_chunk}) from {floor_info['id']}",
                "prediction": f"Cuts multi-chunk prompt reading time ~2× while expanding GPU KV pool to ~{cap + extra_slabs:,} slabs",
                "targets": {"p90_ttft": "down", "tput_per_gpu": "up", "config:chunk": str(new_chunk), "config:gmu": str(new_gmu)},
                "config_patch": {"engine": {"chunk": new_chunk, "gmu": new_gmu}},
                "kill_if": "evictions exceed 20 or p90 TTFT does not drop",
            },
        }

    pressure = (evictions > 0) or (hit_deficit >= 0.02) or (isinstance(hit, (int, float)) and hit < 0.94)
    bloat = swa_share >= 0.40

    if not pressure and not bloat:
        return {
            "status": "healthy",
            "severity": "ok",
            "title": "GPU KV cache pool is balanced",
            "plain_summary": (
                f"Sliding-window rings use {100 * swa_share:.0f}% of the {cap:,}-slab pool with "
                f"{evictions} evictions"
                + (f" and {100 * hit:.1f}% cache hit rate." if isinstance(hit, (int, float)) else ".")
            ),
            "slabs": slabs,
            "lever": None,
        }

    # If the Knowledge Base recorded a fixed prefill step floor, NEVER recommend halving chunk; raise gmu instead.
    if prefill_floor_known:
        new_chunk = max(chunk, min_chunk or chunk)
        new_gmu = max(gmu, 0.93)
    else:
        new_chunk = max(1024, chunk // 2) if chunk > 1024 else chunk
        new_gmu = max(gmu, 0.92)

    extra_slabs = int(round(cap * max(0.0, (new_gmu - gmu) / max(gmu - 0.55, 0.15))))
    new_cap = cap + extra_slabs
    new_swa = int(round(swa * (new_chunk / chunk))) if chunk > 0 else swa
    old_kv_room = max(1, cap - swa)
    new_kv_room = max(1, new_cap - new_swa)
    room_mult = round(new_kv_room / old_kv_room, 2)

    actions = []
    if new_chunk < chunk:
        actions.append(f"reduce chunk size {chunk:,} → {new_chunk:,}")
    if new_gmu > gmu:
        actions.append(f"raise GPU memory share {gmu:.2f} → {new_gmu:.2f}")
    if prefill_floor_known:
        actions.append(f"keep chunk={new_chunk:,} (KB: smaller chunks double cold TTFT)")
    action_text = " and ".join(actions) if actions else "increase KV cache capacity or enable prefix compression"

    host_note = (
        " (2-tier CPU RAM prefix cache requires single-rank DP replicas, so on TP4 we expand GPU gmu directly.)"
        if tp > 1 and (kb_signals or {}).get("tp_blocks_host_tier")
        else ""
    )

    return {
        "status": "bottleneck",
        "severity": "high" if (evictions > 0 and bloat) else "medium",
        "code": "kv_window_slab_bloat" if bloat else "kv_cache_pressure",
        "title": "Short-term window buffers are crowding out long-term conversation memory" if bloat else "Conversation cache is evicting active sessions",
        "plain_summary": (
            f"Temporary sliding-window/compressor rings take {100 * swa_share:.0f}% of the GPU memory pool "
            f"({swa:,} of {cap:,} slabs across {slabs.get('prefix_entries_peak') or '?'} cached prefixes), leaving only "
            f"{old_kv_room:,} slabs for compressed history. That triggered {evictions:,} cache evictions "
            f"({slabs.get('reclaimed_slabs') or 0:,} reclaimed slabs)"
            + (
                f" and dropped cache hit rate to {100 * hit:.1f}% vs vLLM's {100 * ref_hit:.1f}%."
                if isinstance(hit, (int, float)) and isinstance(ref_hit, (int, float))
                else "."
            )
            + host_note
        ),
        "slabs": slabs,
        "projection": {
            "current_chunk": chunk,
            "recommended_chunk": new_chunk,
            "current_gmu": gmu,
            "recommended_gmu": new_gmu,
            "old_kv_headroom_slabs": old_kv_room,
            "projected_kv_headroom_slabs": new_kv_room,
            "compressed_kv_headroom_x": room_mult,
            "kb_guided": prefill_floor_known,
        },
        "lever": {
            "lever": (
                f"Expand GPU KV pool without shrinking chunk ({action_text})"
                if prefill_floor_known
                else f"Shrink sliding-window cache rings ({action_text})"
            ),
            "lane": "sched",
            "phase": "prefill",
            "rule": (
                f"SWA/compressor slabs use {100 * swa_share:.0f}% of GPU pool (>40%) with {evictions} evictions"
                if bloat
                else f"cache hit deficit {100 * hit_deficit:.1f} pts with {evictions} evictions"
            ),
            "prediction": (
                f"~{room_mult:.1f}× more compressed KV headroom ({old_kv_room:,} → ~{new_kv_room:,} slabs), "
                f"cutting evictions near 0 and raising cache hit rate to >=96%"
            ),
            "targets": {
                "cache_hit_rate": "up",
                "prefix_cache_evictions": "down",
                "config:chunk": str(new_chunk),
                "config:gmu": str(new_gmu),
            },
            "config_patch": {"engine": {"chunk": new_chunk, "gmu": new_gmu}},
            "kill_if": f"evictions stay > 20 or cache_hit_rate stays below {100 * ((hit or 0.9) + 0.03):.1f}%",
        },
    }


def audit_prefill_freeze(
    steps: dict | None,
    engine_cfg: dict,
    point: dict | None,
    ref_point: dict | None = None,
    pure_decode_ms: float | None = None,
    *,
    kb_signals: dict | None = None,
) -> dict | None:
    """Detect prefill-induced decode starvation OR mixed-step regressions, guided by KB history."""
    if not point:
        return None
    conc = int(point.get("conc") or 16)
    al = float(point.get("acceptance_length") or 3.51)
    p50_int = _fnum(point.get("p50_intvty"))
    p90_int = _fnum(point.get("p90_intvty"))
    ref_p90_int = _fnum((ref_point or {}).get("p90_intvty"))
    if not p90_int or p90_int <= 0:
        return None

    live_p50_step_ms = (1000.0 * al / p50_int) if p50_int else None
    live_p90_step_ms = 1000.0 * al / p90_int
    ref_p90_step_ms = (1000.0 * al / ref_p90_int) if ref_p90_int else None

    runner = engine_cfg.get("runner_options") or engine_cfg.get("runner") or {}
    sched = engine_cfg.get("scheduler") or {}
    topo = engine_cfg.get("topology") or {}
    mixed_explicit = runner.get("mixed_steps") if "mixed_steps" in runner else sched.get("mixed_steps")
    mixed_on = bool(mixed_explicit)
    mean_prefill_ms = (steps or {}).get("mean_prefill_ms")
    mean_decode_ms = (steps or {}).get("mean_decode_ms")
    mean_mixed_ms = (steps or {}).get("mean_mixed_ms")
    prefill_passes = (steps or {}).get("prefill_passes", 0)
    mixed_passes = (steps or {}).get("mixed_passes", 0)
    mixed_known_off = (mixed_explicit is False) or (mixed_explicit is None and prefill_passes > 0 and mixed_passes == 0)
    draft_tokens = int(engine_cfg.get("draft_tokens") or 5)
    budget = int(sched.get("prefill_budget_while_decoding") or engine_cfg.get("chunk") or 4096)
    gmu = float(engine_cfg.get("gmu") or 0.85)

    decode_ref_ms = pure_decode_ms or live_p50_step_ms
    stall_ratio = (live_p90_step_ms / decode_ref_ms) if decode_ref_ms else None
    pure_beats_ref = bool(pure_decode_ms and ref_p90_step_ms and pure_decode_ms <= ref_p90_step_ms)
    rec = best_mixed_prefill_budget(conc, draft_tokens, target_bucket=1024)
    burst_decode_ms = max(
        float(mean_decode_ms or 0.0),
        0.70 * float(pure_decode_ms) if pure_decode_ms else 17.0,
    )
    turns_rec = recommend_decode_turns(
        burst_decode_ms,
        mean_prefill_ms or 145.0,
        ref_p90_int or 115.0,
        al=al,
    )

    # Case 1: Detect mixed_steps=true eager-verify / small-budget collapse automatically!
    if mixed_on and mixed_passes > 0 and (
        (mean_mixed_ms and mean_mixed_ms >= 120.0)
        or (mean_mixed_ms and decode_ref_ms and mean_mixed_ms >= 3.5 * decode_ref_ms)
        or (ref_p90_int and p90_int < 0.5 * ref_p90_int)
    ):
        mixed_ratio = (mean_mixed_ms / decode_ref_ms) if (mean_mixed_ms and decode_ref_ms) else None
        rec_gmu = max(gmu, 0.93)
        return {
            "status": "bottleneck",
            "severity": "high",
            "code": "mixed_steps_eager_regression",
            "title": "Mixed steps slowed prompt reading dramatically instead of keeping replies smooth",
            "plain_summary": (
                f"{mixed_passes:,} mixed steps averaged {mean_mixed_ms:.1f} ms each"
                + (f" ({mixed_ratio:.1f}× pure decode)" if mixed_ratio else "")
                + f" for only {budget} prompt tokens per step, dropping live p90 speed to {p90_int:.1f} tok/s/user"
                + (f" (vs vLLM's {ref_p90_int:.1f}). " if ref_p90_int else ". ")
                + f"Because mixed steps disable turn overlap and run eager verify on every small chunk, turn mixed_steps OFF, "
                f"restore chunk=4096 with gmu={rec_gmu:.2f}, and increase decode_turns to {turns_rec['decode_turns'][0]}:1."
            ),
            "decomposition": {
                "conc": conc,
                "pure_decode_step_ms": round(pure_decode_ms, 2) if pure_decode_ms else None,
                "mean_mixed_ms": mean_mixed_ms,
                "mixed_passes": mixed_passes,
                "budget": budget,
                "live_p90_intvty": p90_int,
                "ref_p90_intvty": ref_p90_int,
                "recommended_decode_turns": turns_rec,
            },
            "lever": {
                "lever": (
                    f"Revert mixed_steps=false, restore chunk=4096/gmu={rec_gmu:.2f}, and set "
                    f"decode_turns={turns_rec['decode_turns'][0]}:1"
                ),
                "lane": "sched",
                "phase": "prefill",
                "rule": (
                    f"mixed_steps=true averaged {mean_mixed_ms:.1f} ms/step across {mixed_passes:,} passes "
                    f"and dropped p90 interactivity to {p90_int:.1f} tok/s/user"
                    if mean_mixed_ms
                    else f"mixed_steps=true dropped p90 interactivity to {p90_int:.1f} tok/s/user"
                ),
                "prediction": (
                    f"Re-enables turn overlap and full 4096-token prefill chunks (~8× higher prompt throughput per ms), "
                    f"projecting burst interactivity ~{turns_rec['projected_burst_intvty']:.0f} tok/s/user."
                ),
                "targets": {
                    "tput_per_gpu": "up",
                    "p90_intvty": "up",
                    "p90_ttft": "down",
                    "config:mixed_steps": "false",
                    "config:chunk": "4096",
                    "config:gmu": str(rec_gmu),
                    "config:decode_turns": str(turns_rec["decode_turns"][0]),
                },
                "config_patch": {
                    "engine": {"chunk": 4096, "gmu": rec_gmu},
                    "runner": {"mixed_steps": False},
                    "scheduler": {"mixed_steps": False, "prefill_budget_while_decoding": 4096},
                    "decode_turns": turns_rec["decode_turns"],
                },
                "kill_if": f"c{conc} steady-state throughput stays below 24,000 tok/s/GPU or p90 TTFT exceeds 0.73 s",
            },
        }

    # Case 2: Prefill freezes decoders while mixed_steps is OFF -> check KB before recommending mixed_steps!
    if mixed_known_off and ((stall_ratio and stall_ratio >= 1.55) or (mean_prefill_ms and decode_ref_ms and mean_prefill_ms >= 2.5 * decode_ref_ms)):
        rej_mixed = (kb_signals or {}).get("rejected_mixed_steps")
        cur_turns_raw = engine_cfg.get("decode_turns")
        cur_turns = int(cur_turns_raw[0]) if isinstance(cur_turns_raw, (list, tuple)) and cur_turns_raw else None
        p90_ttft = _fnum(point.get("p90_ttft"))
        ref_ttft = _fnum((ref_point or {}).get("p90_ttft"))
        if rej_mixed and cur_turns is not None and cur_turns >= 8 and p90_ttft and ref_ttft and p90_ttft >= 1.8 * ref_ttft:
            return {
                "status": "bottleneck",
                "severity": "high",
                "code": "decode_turns_ttft_stretch",
                "title": f"High decode_turns ({cur_turns}:1) stretches long prompts and hurts time-to-first-token",
                "plain_summary": (
                    f"Setting decode_turns={cur_turns}:1 lifted p90 speed to {p90_int:.1f} tok/s/user, but stretched "
                    f"multi-chunk prompt reading so p90 TTFT reached {p90_ttft:.2f} s (vs vLLM's {ref_ttft:.2f} s) and "
                    f"kept long prompts pinning KV cache longer. Speed up prefill (e.g. TP-sharded prefill indexer) and "
                    f"set decode_turns=6:1 for the best balance."
                ),
                "decomposition": {
                    "conc": conc,
                    "current_decode_turns": cur_turns,
                    "p90_ttft": p90_ttft,
                    "ref_p90_ttft": ref_ttft,
                    "mean_prefill_step_ms": mean_prefill_ms,
                    "recommended_decode_turns": [6, True],
                },
                "lever": {
                    "lever": "Dial decode_turns to 6:1 and accelerate long-context prefill",
                    "lane": "sched",
                    "phase": "prefill",
                    "rule": f"decode_turns={cur_turns} stretched p90 TTFT to {p90_ttft:.2f} s (>=1.8x ref {ref_ttft:.2f} s)",
                    "prediction": "Cuts multi-chunk prompt completion time ~1.6x, freeing KV slabs earlier and lowering p90 TTFT",
                    "targets": {"p90_ttft": "down", "p50_intvty": "up", "config:decode_turns": "6"},
                    "config_patch": {"decode_turns": [6, True]},
                    "kill_if": "c16 p90 interactivity drops below 65 tok/s/user without cutting p90 TTFT",
                },
            }
        if rej_mixed:
            return {
                "status": "bottleneck",
                "severity": "high",
                "code": "prefill_freeze_decode_starvation",
                "title": "Active users pause during prompt bursts — increase decode turns (KB skipped failed mixed steps)",
                "plain_summary": (
                    (
                        f"Pure reply generation already runs in {pure_decode_ms:.1f} ms/step (faster than vLLM's "
                        f"~{ref_p90_step_ms:.1f} ms target), yet live p90 speed drops to {p90_int:.1f} tok/s/user. "
                        if pure_beats_ref and pure_decode_ms and ref_p90_step_ms
                        else f"Live p90 step pace ({live_p90_step_ms:.1f} ms) is {stall_ratio:.1f}× slower than pure decode ({decode_ref_ms:.1f} ms). "
                    )
                    + f"Because Arc's Knowledge Base ({rej_mixed['id']}) already proved mixed_steps regresses on this model, "
                    f"Arc keeps mixed_steps OFF and raises decode_turns to {turns_rec['decode_turns'][0]}:1 so active users "
                    f"make ~{turns_rec['projected_burst_intvty']:.0f} tok/s even during prompt bursts."
                ),
                "decomposition": {
                    "conc": conc,
                    "pure_decode_step_ms": round(pure_decode_ms, 2) if pure_decode_ms else None,
                    "live_p50_step_ms": round(live_p50_step_ms, 2) if live_p50_step_ms else None,
                    "live_p90_step_ms": round(live_p90_step_ms, 2),
                    "ref_p90_step_ms": round(ref_p90_step_ms, 2) if ref_p90_step_ms else None,
                    "stall_ratio_p90_over_pure": round(stall_ratio, 2) if stall_ratio else None,
                    "mean_prefill_step_ms": mean_prefill_ms,
                    "mixed_steps_enabled": mixed_on,
                    "mixed_passes": mixed_passes,
                    "kb_skipped_mixed_steps": rej_mixed["id"],
                    "recommended_decode_turns": turns_rec,
                },
                "lever": {
                    "lever": f"Raise decode_turns to {turns_rec['decode_turns'][0]}:1 (KB: skip failed mixed_steps)",
                    "lane": "sched",
                    "phase": "prefill",
                    "rule": (
                        f"live p90 step ({live_p90_step_ms:.1f} ms) is {stall_ratio:.1f}× pure decode ({decode_ref_ms:.1f} ms) "
                        f"and KB ({rej_mixed['id']}) rejected mixed_steps"
                    ),
                    "prediction": (
                        f"Runs {turns_rec['decode_turns'][0]} overlapped decode steps per 4096-token prefill chunk, "
                        f"projecting ~{turns_rec['projected_burst_intvty']:.0f} tok/s/user during bursts without eager mixed overhead."
                    ),
                    "targets": {
                        "p90_intvty": "up",
                        "p90_itl": "down",
                        "config:decode_turns": str(turns_rec["decode_turns"][0]),
                    },
                    "config_patch": {"decode_turns": turns_rec["decode_turns"]},
                    "kill_if": "p90 TTFT exceeds vLLM target (0.726 s) without lifting p90 interactivity past 114 tok/s/user",
                },
            }

        cp = int(topo.get("cp") or 1)
        tp = int(topo.get("attn_tp") or 1)
        topo_note = (
            f"Current layout (TP{tp}+EP{topo.get('ep', 4)}, CP1) supports coordinated mixed steps."
            if cp == 1
            else f"Current layout uses CP{cp}, which blocks mixed steps; switch to TP{topo.get('ep', 4)}+EP{topo.get('ep', 4)} (CP1) to unlock mixed steps."
        )
        return {
            "status": "bottleneck",
            "severity": "high",
            "code": "prefill_freeze_decode_starvation",
            "title": "Active users are being paused every time a new prompt arrives",
            "plain_summary": (
                (
                    f"Pure reply generation already runs in {pure_decode_ms:.1f} ms/step (faster than vLLM's "
                    f"~{ref_p90_step_ms:.1f} ms target), yet live p90 speed drops to {p90_int:.1f} tok/s/user "
                    f"({live_p90_step_ms:.1f} ms effective step — {stall_ratio:.1f}× slower than pure decode). "
                    if pure_beats_ref and pure_decode_ms and ref_p90_step_ms
                    else f"Live p90 step pace ({live_p90_step_ms:.1f} ms) is {stall_ratio:.1f}× slower than pure decode ({decode_ref_ms:.1f} ms). "
                )
                + f"Because mixed steps are OFF, every prompt chunk ({mean_prefill_ms:.0f} ms average) freezes all {conc} decoding users."
                if mean_prefill_ms
                else f"Because mixed steps are OFF, serial prompt chunks freeze all {conc} decoding users."
            ),
            "decomposition": {
                "conc": conc,
                "pure_decode_step_ms": round(pure_decode_ms, 2) if pure_decode_ms else None,
                "live_p50_step_ms": round(live_p50_step_ms, 2) if live_p50_step_ms else None,
                "live_p90_step_ms": round(live_p90_step_ms, 2),
                "ref_p90_step_ms": round(ref_p90_step_ms, 2) if ref_p90_step_ms else None,
                "stall_ratio_p90_over_pure": round(stall_ratio, 2) if stall_ratio else None,
                "mean_prefill_step_ms": mean_prefill_ms,
                "mixed_steps_enabled": mixed_on,
                "mixed_passes": mixed_passes,
                "recommended_budget": rec,
            },
            "lever": {
                "lever": f"Enable coordinated mixed steps with bucket-aligned prefill budget ({rec['prefill_budget_while_decoding']} tokens)",
                "lane": "sched",
                "phase": "prefill",
                "rule": (
                    f"live p90 step ({live_p90_step_ms:.1f} ms) is {stall_ratio:.1f}× slower than pure decode "
                    f"({decode_ref_ms:.1f} ms) while mixed_steps=false"
                ),
                "prediction": (
                    f"Eliminates full-chunk decoder freezes by co-scheduling {conc} decoders ({rec['verify_rows']} verify rows) "
                    f"with {rec['prefill_budget_while_decoding']} prefill tokens inside the {rec['ffn_bucket']}-row FFN graph bucket "
                    f"({rec['padding_rows']} pad rows). {topo_note}"
                ),
                "targets": {
                    "p90_intvty": "up",
                    "p90_itl": "down",
                    "p90_ttft": "down",
                    "config:mixed_steps": "true",
                    "config:prefill_budget_while_decoding": str(rec["prefill_budget_while_decoding"]),
                },
                "config_patch": {
                    "runner": {"mixed_steps": True},
                    "scheduler": {"mixed_steps": True, "prefill_budget_while_decoding": rec["prefill_budget_while_decoding"]},
                    "decode_turns": None,
                },
                "kill_if": f"c{conc} p90 interactivity fails to rise above {min(110.0, p90_int * 1.5):.0f} tok/s/user",
            },
        }

    # Check CUDA-graph FFN bucket spillover when mixed_steps IS enabled.
    verify_rows = conc * (draft_tokens + 1)
    total_rows = budget + verify_rows
    bucket = next((b for b in FFN_GRAPH_BUCKETS if b >= total_rows), FFN_GRAPH_BUCKETS[-1])
    prev_bucket = max((b for b in FFN_GRAPH_BUCKETS if b < bucket), default=0)
    overshoot = total_rows - prev_bucket
    if mixed_on and prev_bucket >= 512 and 0 < overshoot <= 160 and (bucket - total_rows) >= 256:
        tight = best_mixed_prefill_budget(conc, draft_tokens, target_bucket=prev_bucket)
        return {
            "status": "bottleneck",
            "severity": "medium",
            "code": "mixed_ffn_bucket_spillover",
            "title": "Mixed steps spill slightly past a CUDA graph size bucket",
            "plain_summary": (
                f"With budget {budget} + {verify_rows} verify rows = {total_rows} tokens, mixed steps spill "
                f"{overshoot} tokens past the {prev_bucket}-row graph bucket into the {bucket}-row bucket "
                f"({bucket - total_rows} wasted padding rows). Lowering the budget to {tight['prefill_budget_while_decoding']} "
                f"fits tightly inside {prev_bucket}."
            ),
            "decomposition": {
                "conc": conc,
                "current_budget": budget,
                "total_rows": total_rows,
                "current_bucket": bucket,
                "recommended_budget": tight,
            },
            "lever": {
                "lever": f"Align mixed prefill budget to {tight['prefill_budget_while_decoding']} tokens ({prev_bucket}-row graph bucket)",
                "lane": "sched",
                "phase": "prefill",
                "rule": f"mixed step total rows ({total_rows}) overshoots {prev_bucket}-row bucket by {overshoot} rows",
                "prediction": f"Cuts FFN padding waste from {bucket - total_rows} to {tight['padding_rows']} rows per mixed step",
                "targets": {"p90_intvty": "up", "config:prefill_budget_while_decoding": str(tight["prefill_budget_while_decoding"])},
                "config_patch": {"scheduler": {"prefill_budget_while_decoding": tight["prefill_budget_while_decoding"]}},
                "kill_if": "p90 TTFT regresses by >10% without improving p90 interactivity",
            },
        }

    return {
        "status": "healthy",
        "severity": "ok",
        "title": "Prompt reading and reply decoding are running together smoothly",
        "plain_summary": (
            f"Mixed steps are ON ({mixed_passes:,} mixed passes recorded); p90 interactivity is {p90_int:.1f} tok/s/user"
            + (f" vs vLLM's {ref_p90_int:.1f}." if ref_p90_int else ".")
        ),
        "decomposition": {
            "conc": conc,
            "pure_decode_step_ms": round(pure_decode_ms, 2) if pure_decode_ms else None,
            "live_p50_step_ms": round(live_p50_step_ms, 2) if live_p50_step_ms else None,
            "live_p90_step_ms": round(live_p90_step_ms, 2),
            "mixed_steps_enabled": mixed_on,
            "mixed_passes": mixed_passes,
        },
        "lever": None,
    }


def audit_structural_levers(
    model: str,
    engine_cfg: dict,
    env: dict,
    hidden_dim: int = 4096,
) -> list[dict]:
    """Audit multi-GPU communication, built-but-off switches, and workspace caps for a setting."""
    findings: list[dict] = []
    topo = engine_cfg.get("topology") or {}
    tp = int(topo.get("attn_tp") or 1)
    draft_tokens = int(engine_cfg.get("draft_tokens") or 0)
    chunk = int(engine_cfg.get("chunk") or 4096)
    e = {str(k): str(v) for k, v in (env or {}).items()}

    # 1. TP speculative draft loop full-vocab collective check.
    if tp > 1 and draft_tokens > 0 and e.get("RESIN_M_FUSED_MARKOV") != "1":
        findings.append({
            "code": "tp_draft_vocab_allgather",
            "severity": "high",
            "title": "Speculative drafter sends the entire vocabulary across GPUs on every draft token",
            "plain_summary": (
                f"With TP{tp} and {draft_tokens} draft tokens per step, RESIN_M_FUSED_MARKOV is OFF, so each draft "
                f"token gathers full vocabulary logits across all {tp} GPUs and all-reduces embeddings. Turning on "
                f"local-argmax TP Markov replaces 6 full-vocab gathers with a tiny 2-number NVLink reduction (~1.0 ms/step)."
            ),
            "lever": {
                "lever": "Enable TP local-argmax fused Markov drafting (RESIN_M_FUSED_MARKOV=1)",
                "lane": "step",
                "phase": "decode",
                "rule": f"attn_tp={tp} > 1 with {draft_tokens} draft tokens and RESIN_M_FUSED_MARKOV != 1",
                "prediction": "Saves ~0.95-1.05 ms per decode step (~10% faster 1-user reply speed)",
                "targets": {"p50_itl": "down", "p90_intvty": "up", "config:RESIN_M_FUSED_MARKOV": "1"},
                "config_patch": {"env": {"RESIN_M_FUSED_MARKOV": "1"}},
                "kill_if": "draft step time improves by <0.3 ms or output differs from eager reference",
            },
        })

    # 2. Hopper Programmatic Dependent Launch (PDL) built-but-off check.
    if e.get("RESIN_M_PDL") != "1":
        findings.append({
            "code": "built_but_off_pdl",
            "severity": "medium",
            "title": "Hopper kernel-overlap flag (PDL) is built into the engine but switched off",
            "plain_summary": (
                "Programmatic Dependent Launch (RESIN_M_PDL=1) lets consecutive Hopper kernels overlap their "
                "startup and epilogue inside CUDA graphs, trimming launch gaps at small batch sizes."
            ),
            "lever": {
                "lever": "Turn on Hopper kernel overlap (RESIN_M_PDL=1)",
                "lane": "step",
                "phase": "decode",
                "rule": "RESIN_M_PDL is built and verified graph-safe, yet off in this setting",
                "prediction": "Saves ~0.1-0.2 ms per decode step at 1-4 users",
                "targets": {"p50_itl": "down", "config:RESIN_M_PDL": "1"},
                "config_patch": {"env": {"RESIN_M_PDL": "1"}},
                "kill_if": "decode step regresses or graph capture fails",
            },
        })

    # 3. Ordered stream-K MoE check (requires deterministic graph-safe sort).
    if e.get("ARC_HOPPER_MOE") == "vllm" and e.get("RESIN_M_MOE_ORDERED") != "1":
        findings.append({
            "code": "built_but_off_moe_ordered",
            "severity": "medium",
            "title": "Faster deterministic MoE kernel (ordered stream-K) is switched off",
            "plain_summary": (
                "RESIN_M_MOE_ORDERED=1 speeds up Hopper routed-expert GEMMs by ~13% at 16 users while staying "
                "bit-exact for CUDA graph replay (requires deterministic moe_align_block_size sorting)."
            ),
            "lever": {
                "lever": "Enable deterministic ordered stream-K MoE (RESIN_M_MOE_ORDERED=1)",
                "lane": "kernels",
                "phase": "decode",
                "rule": "ARC_HOPPER_MOE=vllm with RESIN_M_MOE_ORDERED != 1",
                "prediction": "~10-13% faster MoE execution at 8-16 users",
                "targets": {"p50_itl": "down", "config:RESIN_M_MOE_ORDERED": "1"},
                "config_patch": {"env": {"RESIN_M_MOE_ORDERED": "1"}},
                "kill_if": "CUDA graph capture fails bit-exact check",
            },
        })

    # 4. MNNVL workspace overflow check for prefill chunks.
    chunk_bytes = chunk * hidden_dim * 2  # BF16 activations
    if tp > 1 and chunk_bytes > MNNVL_WORKSPACE_BYTES:
        findings.append({
            "code": "mnnvl_workspace_overflow",
            "severity": "high",
            "title": "Prompt chunks exceed fast NVLink all-reduce workspace and fall back to slow NCCL",
            "plain_summary": (
                f"A {chunk:,}-token BF16 chunk ({chunk_bytes / (1024 ** 2):.1f} MB) exceeds the "
                f"{MNNVL_WORKSPACE_BYTES / (1024 ** 2):.0f} MB FlashInfer MNNVL workspace cap, forcing prefill "
                f"all-reduces onto slower NCCL."
            ),
            "lever": {
                "lever": f"Keep chunk size within MNNVL workspace cap (<= {MNNVL_WORKSPACE_BYTES // (hidden_dim * 2):,} tokens)",
                "lane": "step",
                "phase": "prefill",
                "rule": f"chunk activation bytes ({chunk_bytes}) > MNNVL cap ({MNNVL_WORKSPACE_BYTES})",
                "prediction": "Keeps 100% of prefill all-reduces on FlashInfer MNNVL (0 NCCL fallbacks)",
                "targets": {"p90_ttft": "down", "config:chunk": str(min(chunk, MNNVL_WORKSPACE_BYTES // (hidden_dim * 2)))},
                "config_patch": {"engine": {"chunk": min(chunk, MNNVL_WORKSPACE_BYTES // (hidden_dim * 2))}},
                "kill_if": "NCCL collectives still appear in prefill profile",
            },
        })

    # 5. Replicated TP prefill sparse indexer sharding check.
    cp = int(topo.get("cp") or 1)
    if tp > 1 and cp == 1 and e.get("ARC_HOPPER_INDEXER") == "vllm" and e.get("RESIN_M_TP_PREFILL_INDEXER") != "1":
        findings.append({
            "code": "tp_replicated_prefill_indexer",
            "severity": "high",
            "title": f"All {tp} GPUs repeat the exact same sparse-indexer scoring during prompt reading",
            "plain_summary": (
                f"With TP{tp} and CP1, all {tp} GPUs compute identical FP8 sparse-indexer logits and top-k selection "
                f"across every prompt row (up to ~50-60 ms/chunk at long context). Sharding prompt rows across the "
                f"{tp} GPUs (RESIN_M_TP_PREFILL_INDEXER=1) and gathering compact int32 indices is {tp}× faster and bit-exact."
            ),
            "lever": {
                "lever": f"Shard prefill sparse indexer across {tp} TP GPUs (RESIN_M_TP_PREFILL_INDEXER=1)",
                "lane": "kernels",
                "phase": "prefill",
                "rule": f"attn_tp={tp} > 1, cp=1, ARC_HOPPER_INDEXER=vllm with RESIN_M_TP_PREFILL_INDEXER != 1",
                "prediction": f"~{tp}× faster prefill indexer (~7 ms/chunk saved at 98k context, ~45 ms/chunk at 645k)",
                "targets": {"p90_ttft": "down", "tput_per_gpu": "up", "config:RESIN_M_TP_PREFILL_INDEXER": "1"},
                "config_patch": {"env": {"RESIN_M_TP_PREFILL_INDEXER": "1"}},
                "kill_if": "prefill indexer output differs from full-row baseline",
            },
        })

    return findings


def _latest_neon_runs(root: Path, setting: str | None = None) -> tuple[dict | None, Path | None, dict | None]:
    """Find the latest Neon AgentX run JSON (+ its artifact dir) and latest step profile JSON."""
    d = root / "runs" / "neon-dsv41"
    if not d.is_dir():
        return None, None, None
    agentx_files = sorted(d.glob("*-agentx-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    profile_files = sorted(d.glob("*-profile-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)

    ax_doc = ax_dir = None
    for f in agentx_files:
        try:
            doc = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if setting and doc.get("setting") != setting:
            continue
        if (doc.get("result") or {}).get("points"):
            ax_doc = doc
            cand = d / f.stem
            ax_dir = cand if cand.is_dir() else None
            break

    def _has_profile(doc: dict) -> bool:
        res = doc.get("result") or {}
        return bool(((res.get("step") or {}).get("regimes")) or res.get("step_decode") or res.get("decode"))

    prof_doc = None
    for f in profile_files:
        try:
            doc = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if setting and doc.get("setting") != setting:
            continue
        if _has_profile(doc):
            prof_doc = doc
            break
    if prof_doc is None and setting is not None:
        # Fall back to newest completed profile of any setting if the setting itself wasn't profiled separately.
        for f in profile_files:
            try:
                doc = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if _has_profile(doc):
                prof_doc = doc
                break
    return ax_doc, ax_dir, prof_doc


def _pure_decode_ms_for_conc(prof_doc: dict | None, conc: int) -> float | None:
    if not prof_doc:
        return None
    res = prof_doc.get("result") or {}
    regimes = (res.get("step") or {}).get("regimes") or []
    if isinstance(regimes, list):
        for r in regimes:
            if int(r.get("batch") or r.get("users") or 0) == conc:
                for mk in ("wall_ms", "median_ms", "wall_ms_mean", "gpu_busy_ms"):
                    v = _fnum(r.get(mk))
                    if v is not None:
                        return v
    for key in ("step_decode", "decode"):
        rows = res.get(key)
        if isinstance(rows, list):
            for r in rows:
                if int(r.get("users") or r.get("batch") or 0) == conc:
                    for mk in ("median_ms", "wall_ms", "p50_ms", "step_ms"):
                        v = _fnum(r.get(mk))
                        if v is not None:
                            return v
        elif isinstance(rows, dict):
            for k, v in rows.items():
                if str(k).startswith(f"{conc}:") or str(k) in (f"b{conc}", str(conc)):
                    if isinstance(v, dict):
                        for mk in ("median_ms", "wall_ms", "p50_ms", "step_ms"):
                            x = _fnum(v.get(mk))
                            if x is not None:
                                return x
                    elif isinstance(v, (int, float)):
                        return float(v)
    return None


def audit_profile_kernels(prof_doc: dict | None) -> list[dict]:
    """Detect tiny-kernel masking launches and unexpected NCCL fallbacks inside captured decode/prefill profiles."""
    if not prof_doc:
        return []
    regimes = ((prof_doc.get("result") or {}).get("step") or {}).get("regimes") or []
    if not regimes:
        return []
    b1 = next((r for r in regimes if int(r.get("batch") or 0) == 1), regimes[0])
    kernels = b1.get("kernels") or []
    findings: list[dict] = []

    nccl_us = sum(float(k.get("us_per_step") or 0) for k in kernels if "nccl" in str(k.get("name") or "").lower())
    nccl_calls = sum(float(k.get("calls") or 0) for k in kernels if "nccl" in str(k.get("name") or "").lower())
    if nccl_calls >= 1 and nccl_us >= 200.0:
        findings.append({
            "code": "profile_nccl_in_decode",
            "severity": "medium",
            "title": f"Slow cross-GPU collectives ({int(round(nccl_calls))} NCCL calls/step) inside decode",
            "plain_summary": (
                f"The 1-user decode step spends {nccl_us / 1000.0:.2f} ms across {int(round(nccl_calls))} NCCL "
                f"calls (e.g., full-vocab gathers or un-fused reduces) instead of one-shot NVLink memory transfers."
            ),
            "lever": {
                "lever": "Replace decode NCCL collectives with NVLink one-shot/local-argmax paths",
                "lane": "step",
                "phase": "decode",
                "rule": f"{int(round(nccl_calls))} NCCL calls taking {nccl_us:.0f} us/step in b1 decode profile",
                "prediction": f"Recovers up to {nccl_us / 1000.0:.2f} ms per decode step",
                "targets": {"p50_itl": "down", "p90_intvty": "up"},
                "kill_if": "decode step time improves by <0.2 ms",
            },
        })

    # Detect per-layer tiny masking/indexing ops (>= 80 calls/step at < 8 us/call).
    tiny_mask_calls = 0.0
    tiny_mask_us = 0.0
    for k in kernels:
        name = str(k.get("name") or "").lower()
        calls = float(k.get("calls") or 0)
        us = float(k.get("us_per_step") or 0)
        if calls >= 40 and any(tok in name for tok in ("arange", "where", "lt_kernel", "compare_scalar")):
            tiny_mask_calls += calls
            tiny_mask_us += us
    if tiny_mask_calls >= 80:
        findings.append({
            "code": "profile_per_layer_mask_launches",
            "severity": "medium",
            "title": f"{int(round(tiny_mask_calls))} tiny masking kernels launched every decode step",
            "plain_summary": (
                f"Every decode step launches {int(round(tiny_mask_calls))} tiny PyTorch masking kernels "
                f"({tiny_mask_us:.0f} µs compute plus CUDA-graph launch gaps) across layers. Fusing the active-row "
                f"bound directly into the routing/combine Triton kernels eliminates them."
            ),
            "lever": {
                "lever": "Fuse active-row masking scalar directly into MoE align and combine kernels",
                "lane": "kernels",
                "phase": "decode",
                "rule": f"{int(round(tiny_mask_calls))} per-layer masking launches in b1 decode profile",
                "prediction": f"Eliminates {int(round(tiny_mask_calls))} launches/step (~{max(0.15, tiny_mask_us / 1000.0):.2f} ms/step)",
                "targets": {"p50_itl": "down"},
                "kill_if": "eager vs graph parity fails or step time regresses",
            },
        })
    # 5. Replicated TP prefill sparse indexer sharding check.
    cp = int(topo.get("cp") or 1)
    if tp > 1 and cp == 1 and e.get("ARC_HOPPER_INDEXER") == "vllm" and e.get("RESIN_M_TP_PREFILL_INDEXER") != "1":
        findings.append({
            "code": "tp_replicated_prefill_indexer",
            "severity": "high",
            "title": f"All {tp} GPUs repeat the exact same sparse-indexer scoring during prompt reading",
            "plain_summary": (
                f"With TP{tp} and CP1, all {tp} GPUs compute identical FP8 sparse-indexer logits and top-k selection "
                f"across every prompt row (up to ~50-60 ms/chunk at long context). Sharding prompt rows across the "
                f"{tp} GPUs (RESIN_M_TP_PREFILL_INDEXER=1) and gathering compact int32 indices is {tp}× faster and bit-exact."
            ),
            "lever": {
                "lever": f"Shard prefill sparse indexer across {tp} TP GPUs (RESIN_M_TP_PREFILL_INDEXER=1)",
                "lane": "kernels",
                "phase": "prefill",
                "rule": f"attn_tp={tp} > 1, cp=1, ARC_HOPPER_INDEXER=vllm with RESIN_M_TP_PREFILL_INDEXER != 1",
                "prediction": f"~{tp}× faster prefill indexer (~7 ms/chunk saved at 98k context, ~45 ms/chunk at 645k)",
                "targets": {"p90_ttft": "down", "tput_per_gpu": "up", "config:RESIN_M_TP_PREFILL_INDEXER": "1"},
                "config_patch": {"env": {"RESIN_M_TP_PREFILL_INDEXER": "1"}},
                "kill_if": "prefill indexer output differs from full-row baseline",
            },
        })

    return findings


def _kb_lessons(model: str, root: Path, limit: int = 8) -> list[dict]:
    """Read verified self-learned lessons from Arc Neon's knowledge base."""
    from arc.kb import store
    out = []
    try:
        findings = store.load(include_store=True)
    except Exception:  # noqa: BLE001
        return []
    key = model.split("/")[-1].lower().split("-")[0]
    for f in reversed(findings):
        fam = str((f.scope or {}).get("family") or "").lower()
        if not (f.id.startswith("neon-") or key in f.id.lower() or key in fam):
            continue
        if f.kind not in ("lever_result", "fact"):
            continue
        out.append({
            "id": f.id,
            "date": f.date,
            "kind": f.kind,
            "claim": f.claim,
            "verdict": (f.effect or {}).get("verdict") if isinstance(f.effect, dict) else "learned",
            "effect": f.effect,
            "features": (f.scope or {}).get("features") or [],
            "levers": f.levers or [],
        })
        if len(out) >= limit:
            break
    return out


def diagnose_model(model: str, setting: str | None = None, root: Path | None = None) -> dict:
    """Run the full autonomous multi-step diagnostic pipeline for a model and return plain-English findings."""
    root = Path(root) if root else ledger.ROOT
    ax_doc, ax_dir, prof_doc = _latest_neon_runs(root, setting=setting)

    # Also read the configured setting directly from infra/launcher/deepseek_v41.json if available.
    settings_file = root / "infra" / "launcher" / "deepseek_v41.json"
    cfg_settings = {}
    if settings_file.is_file() and "deepseek" in model.lower():
        try:
            cfg_settings = (json.loads(settings_file.read_text()).get("settings") or {})
        except (OSError, ValueError):
            cfg_settings = {}

    active_setting = setting or (ax_doc.get("setting") if ax_doc else None) or ("neon-tp4-v4" if "neon-tp4-v4" in cfg_settings else "neon-tp4-v3" if "neon-tp4-v3" in cfg_settings else None)
    engine_cfg: dict = {}
    env: dict = {}
    if ax_doc and (not setting or ax_doc.get("setting") == setting):
        engine_cfg = dict((ax_doc.get("result") or {}).get("engine_config") or ax_doc.get("overrides") or {})
        env = dict(engine_cfg.get("env") or (ax_doc.get("overrides") or {}).get("env") or {})
        if "decode_turns" not in engine_cfg:
            dt = (ax_doc.get("overrides") or {}).get("decode_turns")
            if dt is None and active_setting and active_setting in cfg_settings:
                dt = cfg_settings[active_setting].get("decode_turns")
            if dt is not None:
                engine_cfg["decode_turns"] = dt
    elif active_setting and active_setting in cfg_settings:
        s = cfg_settings[active_setting]
        engine_cfg = {
            **(s.get("engine") or {}),
            "runner_options": s.get("runner") or {},
            "scheduler": s.get("scheduler") or {},
            "topology": s.get("layout") or {},
            "decode_turns": s.get("decode_turns"),
        }
        env = dict(s.get("env") or {})

    points = ((ax_doc or {}).get("result") or {}).get("points") or []
    # Pick the highest concurrency point (e.g. c16) for cache/freeze diagnosis.
    focus_pt = max(points, key=lambda p: int(p.get("conc") or 0)) if points else None
    conc = int((focus_pt or {}).get("conc") or 16)
    ref_pt = PUBLISHED_VLLM_DSV41.get(conc) if "deepseek" in model.lower() else None

    metrics: dict = {}
    trace_windows: dict | None = None
    if ax_dir:
        csv_file = ax_dir / f"c{conc}__aiperf_artifacts__server_metrics_export.csv"
        if not csv_file.is_file():
            csv_file = ax_dir / "server_metrics_export.csv"
        if csv_file.is_file():
            metrics = parse_server_metrics_csv(csv_file)
        trace_file = ax_dir / f"c{conc}__aiperf_artifacts__profile_export.jsonl"
        if trace_file.is_file():
            gpus = int((engine_cfg.get("topology") or {}).get("world_size") or 4)
            trace_windows = analyze_trace_windows(trace_file, gpus=gpus)

    slabs = extract_slab_stats(metrics)
    steps = extract_step_stats(metrics)
    pure_ms = _pure_decode_ms_for_conc(prof_doc, conc)
    kb_signals = _kb_lever_signals(model, root)

    # Only run b1 profile kernel audit when the profile belongs to the diagnosed setting (avoids stale v2 warnings on v3+).
    prof_matches = bool(prof_doc and (not active_setting or prof_doc.get("setting") == active_setting))

    cache_diag = audit_cache_slabs(slabs, engine_cfg, focus_pt, ref_pt, steps=steps, kb_signals=kb_signals)
    freeze_diag = audit_prefill_freeze(steps, engine_cfg, focus_pt, ref_pt, pure_decode_ms=pure_ms, kb_signals=kb_signals)
    struct_diags = audit_structural_levers(model, engine_cfg, env)
    kernel_diags = audit_profile_kernels(prof_doc) if prof_matches else []

    diagnostics: list[dict] = []
    levers: list[dict] = []
    for item in (cache_diag, freeze_diag):
        if item:
            diagnostics.append(item)
            if item.get("lever"):
                levers.append(item["lever"])
    for item in (*struct_diags, *kernel_diags):
        diagnostics.append({**item, "status": "bottleneck"})
        if item.get("lever"):
            levers.append(item["lever"])

    # Rank levers: high severity first, then sched/prefill bottlenecks before micro-step wins.
    sev_order = {"high": 0, "medium": 1, "low": 2, "ok": 3}
    ranked_levers = []
    for idx, lv in enumerate(levers, 1):
        ranked_levers.append({"rank": idx, **lv})

    diagnostics.sort(key=lambda d: sev_order.get(d.get("severity", "ok"), 3))

    return {
        "model": model,
        "setting": active_setting,
        "source_run": ax_doc.get("tag") if ax_doc else None,
        "source_profile": prof_doc.get("tag") if prof_doc else None,
        "focus_users": conc,
        "diagnostics": diagnostics,
        "proposed_levers": ranked_levers,
        "cache_slabs": slabs,
        "step_breakdown": steps,
        "steady_state_window": trace_windows,
        "kb_guided": any(kb_signals.values()),
        "lessons": _kb_lessons(model, root),
    }


def record_learning(
    *,
    finding_id: str,
    claim: str,
    lever_name: str,
    verdict: str,
    metric: str,
    baseline: float | None,
    value: float | None,
    evidence_paths: list[str],
    features: list[str],
    family: str = "deepseek_v41",
    hardware: str = "H200",
    conc: list[int] | None = None,
    kind: str = "lever_result",
    topics: list[str] | None = None,
    structured: dict | None = None,
    root: Path | None = None,
) -> dict:
    """Persist a verified multi-step lesson into Arc Neon's hash-chained Knowledge Base."""
    from arc.kb import store

    root = Path(root) if root else ledger.ROOT
    delta_pct = round(100.0 * (value / baseline - 1.0), 1) if (baseline and value is not None) else None
    evidence = [
        {"kind": "artifact" if p.startswith(("runs/", "data/")) else ("doc" if p.startswith("docs/") else "code"), "path": p}
        for p in evidence_paths if p
    ]
    if not evidence:
        raise ValueError("at least one local evidence file path is required")
    finding = store.Finding(
        id=finding_id,
        claim=claim,
        kind=kind,
        scope={
            "family": family,
            "hardware": hardware,
            "engine": "resin",
            "workload": "agentx",
            "conc": conc or [1, 16],
            "features": features,
        },
        evidence=evidence,
        date=time.strftime("%Y-%m-%d"),
        confidence="high",
        measured_by="arc-neon-autonomy",
        source="ours",
        topics=topics or ["scheduling", "decode", "prefill"],
        levers=[store.lever_id(lever_name)] if kind == "lever_result" else [],
        effect=(
            {
                "verdict": verdict,
                "metric": metric,
                "baseline": baseline,
                "value": value,
                "delta_pct": delta_pct,
            }
            if kind == "lever_result"
            else None
        ),
        structured=dict(structured or {}),
    )
    sha = store.add(finding, root=root)
    return {"id": finding_id, "sha": sha, "delta_pct": delta_pct}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diagnose")
    d.add_argument("--model", required=True)
    d.add_argument("--setting", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "diagnose":
        print(json.dumps(diagnose_model(a.model, setting=a.setting), indent=1))


if __name__ == "__main__":
    main()
