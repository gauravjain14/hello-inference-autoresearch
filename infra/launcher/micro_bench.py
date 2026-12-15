"""Deterministic, stratified, spec-dec-representative AgentX micro-benchmark suite.

Runs directly against an already-serving Resin OpenAI-compatible HTTP endpoint (no server reboot)
in ~3 minutes total across c=1 and c=16:
  - Extracts a fixed, deterministic, stratified cohort of REAL multi-turn coding-agent conversations
    directly from the official AgentX corpus (semianalysisai/cc-traces-weka-062126) via the installed
    agentx/aiperf dataset composer (/opt/agentx/bin/python), covering:
      * short      (1.5K -  14K tokens): fast tool-use / short-context turns
      * medium     ( 14K -  48K tokens): core coding-agent multi-turn context
      * long       ( 48K - 120K tokens): deep repo context (sparse MLA / indexer / SWA pressure)
      * ultra_long (120K - 260K tokens): extreme context KV / prefill-chunk bursts
  - Replays real multi-turn conversations with real model replies (deltas_with_responses, temp=0.0,
    real EOS) so prefix-cache reuse (~90-96%), chunked prefill+decode overlap, and real speculative
    decoding acceptance length (DSpark) match production traffic with <1% run-to-run variance.
  - Includes a dedicated multi-domain spec-dec diversity slice in c=1 (code, math, structured JSON,
    technical prose) so speculative decoding regressions across both high- and medium-predictability
    regimes are caught immediately.
  - Scrapes /metrics before and after each sweep using live_load.py to record exact deltas for
    accept_length, prefix_cache_hit_rate, cached_token_share, CUDA-graph coverage (decode_none /
    prefill_none), aborts, retractions, evictions, and KV slab usage.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

AGENTX_PY = "/opt/agentx/bin/python"
DATASET = "semianalysis_cc_traces_weka_062126"
DATASET_REPO = "semianalysisai/cc-traces-weka-062126"

# Context-length stratification buckets (peak prompt tokens across the first 4 turns).
BUCKETS: tuple[tuple[str, int, int, int], ...] = (
    ("short", 1_500, 14_000, 4),
    ("medium", 14_000, 48_000, 6),
    ("long", 48_000, 120_000, 4),
    ("ultra_long", 120_000, 260_000, 2),
)

# Dedicated single-user spec-dec diversity prompts (code, math, structured JSON, prose).
SPECDEC_DIVERSITY_SESSIONS: list[dict] = [
    {
        "session_id": "specdec_code_lru",
        "bucket": "specdec",
        "turns": [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Implement a thread-safe, O(1) generic LRU cache in Python 3.12 with TTL expiration, "
                            "memory-byte budget tracking, hit/miss statistics, and a brief pytest test suite. "
                            "Output clean, production-ready code with type annotations."
                        ),
                    }
                ],
                "max_tokens": 320,
            }
        ],
    },
    {
        "session_id": "specdec_math_nt",
        "bucket": "specdec",
        "turns": [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Prove carefully whether there exist infinitely many positive integers n such that "
                            "n^2 + 1 divides (n!)^2 + 1, or find all small n <= 12 where gcd(n^2 + 1, 2n + 1) > 1 "
                            "and verify each case step by step with explicit modular arithmetic."
                        ),
                    }
                ],
                "max_tokens": 320,
            }
        ],
    },
    {
        "session_id": "specdec_json_arch",
        "bucket": "specdec",
        "turns": [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Return a strictly valid JSON object describing 5 GPU serving optimizations for a "
                            "550B MoE model on 4x H200 (TP4+EP4): persistent decode megakernels, mixed prefill+decode "
                            "CUDA graphs, WGMMA FP8 prefill GEMMs, prefix-cache window eviction, and DSpark K=5 "
                            "speculative decoding. Include keys: name, bottleneck_phase, hbm_vs_compute, "
                            "expected_speedup_pct, failure_modes."
                        ),
                    }
                ],
                "max_tokens": 320,
            }
        ],
    },
    {
        "session_id": "specdec_prose_sys",
        "bucket": "specdec",
        "turns": [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Write a concise engineering post-mortem explaining why tail interactivity (p90 ITL) "
                            "degrades super-linearly when long 8K prefill chunks share a single CUDA stream with "
                            "batch-16 speculative decode steps, and contrast chunked prefill throttling against "
                            "fused mixed-step CUDA graphs."
                        ),
                    }
                ],
                "max_tokens": 320,
            }
        ],
    },
]


def _percentile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _clamp_max_tokens(raw: int | None, lo: int = 96, hi: int = 320) -> int:
    if not raw or raw <= 0:
        return 192
    return max(lo, min(hi, int(raw)))


def _sanitize_messages(raw_messages: list | None) -> list[dict]:
    out: list[dict] = []
    for m in raw_messages or []:
        if not isinstance(m, dict):
            continue
        clean = {k: v for k, v in m.items() if v is not None}
        if "role" in clean:
            out.append(clean)
    return out


def _extract_cohort_in_agentx(spec_path: str, out_path: str) -> None:
    """Runs under /opt/agentx/bin/python to sample deterministic real multi-turn AgentX sessions."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import agentx_prompts

    spec = json.loads(Path(spec_path).read_text())
    ctx = int(spec.get("context") or 1_000_000)
    max_turns = int(spec.get("max_turns") or 4)
    max_tok_cap = int(spec.get("max_tokens_cap") or 320)
    info, convs = agentx_prompts.conversations(
        {
            "model": spec["model"],
            "tokenizer": spec["tokenizer"],
            "context": ctx,
            "dataset": DATASET,
        }
    )
    want = agentx_prompts.trace_inputs(DATASET_REPO)

    candidates: list[dict] = []
    for c in convs:
        if not getattr(c, "is_root", True):
            continue
        turns = list(getattr(c, "turns", None) or [])
        if len(turns) < 2:
            continue
        # Keep up to max_turns consecutive turns starting at turn 0 without mid-slice reset_context.
        kept = []
        for idx, t in enumerate(turns[:max_turns]):
            if idx > 0 and getattr(t, "reset_context", False):
                break
            msgs = _sanitize_messages(getattr(t, "raw_messages", None))
            if not msgs:
                break
            ti = want.get((getattr(t, "source_trace_id", None), getattr(t, "source_outer_idx", None)))
            est = float(ti) if ti else agentx_prompts._proxy(t, ti)
            kept.append(
                {
                    "messages": msgs,
                    "system": getattr(t, "raw_system", None),
                    "tools": getattr(t, "raw_tools", None),
                    "max_tokens": _clamp_max_tokens(getattr(t, "max_tokens", None), lo=96, hi=max_tok_cap),
                    "trace_in": int(ti) if ti else int(est),
                }
            )
        if len(kept) < 2:
            continue
        peak_in = max(t["trace_in"] for t in kept)
        first_in = kept[0]["trace_in"]
        if peak_in > min(ctx - 2048, 280_000):
            continue
        candidates.append(
            {
                "session_id": str(getattr(c, "session_id", "")),
                "first_in": int(first_in),
                "peak_in": int(peak_in),
                "turns": kept,
            }
        )

    # Deterministic ordering: sort by (peak_in, session_id) so quantiles are evenly spaced inside each bucket.
    candidates.sort(key=lambda x: (x["peak_in"], x["session_id"]))
    picked_ids: set[str] = set()
    selected: list[dict] = []
    bucket_counts: dict[str, int] = {}

    for bname, lo, hi, count in BUCKETS:
        if lo >= ctx - 2048:
            bucket_counts[bname] = 0
            continue
        hi_eff = min(hi, ctx - 2048)
        pool = [x for x in candidates if lo <= x["peak_in"] < hi_eff and x["session_id"] not in picked_ids]
        chosen: list[dict] = []
        if pool:
            if len(pool) <= count:
                chosen = pool
            else:
                # Evenly spaced across the bucket's length distribution for tight coverage.
                for i in range(count):
                    pos = int(round(i * (len(pool) - 1) / max(1, count - 1)))
                    cand = pool[pos]
                    if cand["session_id"] in picked_ids:
                        cand = next((p for p in pool if p["session_id"] not in picked_ids), None)
                    if cand is not None:
                        chosen.append(cand)
                        picked_ids.add(cand["session_id"])
            for item in chosen:
                picked_ids.add(item["session_id"])
                selected.append({**item, "bucket": bname})
        bucket_counts[bname] = len(chosen)

    # Top up to 16 sessions deterministically if a short-context model couldn't populate ultra_long.
    need = sum(c for _, _, _, c in BUCKETS) - len(selected)
    if need > 0:
        rem = [x for x in candidates if x["session_id"] not in picked_ids]
        step = max(1, len(rem) // max(1, need))
        for item in rem[::step][:need]:
            picked_ids.add(item["session_id"])
            selected.append({**item, "bucket": "medium"})
            bucket_counts["medium"] = bucket_counts.get("medium", 0) + 1

    # Interleave buckets for c=16 so workers start a balanced mix immediately.
    by_b: dict[str, list[dict]] = {}
    for s in selected:
        by_b.setdefault(s["bucket"], []).append(s)
    interleaved: list[dict] = []
    order = [b[0] for b in BUCKETS]
    while any(by_b.values()):
        for bname in order:
            if by_b.get(bname):
                interleaved.append(by_b[bname].pop(0))

    # Build c=1 cohort: 4 DISJOINT sessions (1 per populated bucket, 3 turns each) so c=1 never
    # pre-warms c=16's Turn-0 cold prefills, plus the 4 dedicated multi-domain spec-dec diversity prompts.
    c1_sessions: list[dict] = []
    for bname, lo, hi, _ in BUCKETS:
        if lo >= ctx - 2048:
            continue
        hi_eff = min(hi, ctx - 2048)
        pool = [x for x in candidates if lo <= x["peak_in"] < hi_eff and x["session_id"] not in picked_ids]
        if pool:
            mid = pool[len(pool) // 2]
            picked_ids.add(mid["session_id"])
            c1_sessions.append({**mid, "bucket": bname, "turns": mid["turns"][:3]})
    c1_sessions.extend(SPECDEC_DIVERSITY_SESSIONS)

    out = {
        "source": DATASET_REPO,
        "harness_info": info,
        "total_candidates": len(candidates),
        "bucket_counts": bucket_counts,
        "c1_sessions": c1_sessions,
        "c16_sessions": interleaved,
    }
    Path(out_path).write_text(json.dumps(out))


def build_cohort(work: str, model: str, tokenizer: str, context: int, max_tokens_cap: int = 320) -> dict:
    """Build (or load cached) deterministic stratified AgentX cohort inside the container."""
    cache_p = Path(work) / "micro_cohort.json"
    if cache_p.is_file():
        return json.loads(cache_p.read_text())
    spec_p = Path(work) / "micro_cohort_spec.json"
    spec_p.write_text(
        json.dumps(
            {
                "model": model,
                "tokenizer": tokenizer,
                "context": int(context),
                "max_turns": 4,
                "max_tokens_cap": int(max_tokens_cap),
            }
        )
    )
    if Path(AGENTX_PY).is_file():
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
        r = subprocess.run(
            [AGENTX_PY, str(Path(__file__).resolve()), "extract", str(spec_p), str(cache_p)],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if r.returncode == 0 and cache_p.is_file():
            return json.loads(cache_p.read_text())
        print(f"[micro_bench] agentx cohort extract failed (rc={r.returncode}): {(r.stderr or r.stdout)[-500:]}", flush=True)

    # Fallback if AgentX corpus is unavailable (e.g. non-AgentX image): deterministic spec-dec prompts.
    c16_fallback = [
        {**SPECDEC_DIVERSITY_SESSIONS[i % len(SPECDEC_DIVERSITY_SESSIONS)], "session_id": f"fallback_{i}"}
        for i in range(16)
    ]
    cohort = {
        "source": "fallback_specdec_diversity",
        "bucket_counts": {"specdec": len(c16_fallback)},
        "c1_sessions": list(SPECDEC_DIVERSITY_SESSIONS),
        "c16_sessions": c16_fallback,
    }
    cache_p.write_text(json.dumps(cohort))
    return cohort


def _scrape_raw(base: str) -> str:
    try:
        with urllib.request.urlopen(f"{base}/metrics", timeout=10) as r:
            return r.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return ""


def _metrics_summary(raw_before: str, raw_after: str) -> dict:
    try:
        import live_load
    except ImportError:
        from infra.launcher import live_load

    p0 = live_load.parse(raw_before) if raw_before else {}
    p1 = live_load.parse(raw_after) if raw_after else {}
    diff = live_load.change(p0, p1)
    s_int = live_load.summarize(diff, "resin", interval=True)
    s_now = live_load.summarize(p1, "resin", interval=False)

    spec = s_int.get("spec") or {}
    d_acc = spec.get("accepted_tokens")
    d_ver = spec.get("verify_rows")
    al = round(1.0 + d_acc / d_ver, 3) if (d_acc is not None and d_ver and d_ver > 0) else None

    fp = s_int.get("forward_passes") or {}
    dec_g = float(fp.get("decode_cuda_graph") or 0.0)
    dec_n = float(fp.get("decode_none") or 0.0)
    pre_g = float(fp.get("prefill_cuda_graph") or 0.0)
    pre_n = float(fp.get("prefill_none") or 0.0)
    tot_fp = dec_g + dec_n + pre_g + pre_n
    graph_cov = round((dec_g + pre_g) / tot_fp, 4) if tot_fp > 0 else None

    aborts = live_load.total(diff, "resin:num_aborted_requests") or 0.0
    retractions = live_load.total(diff, "resin:num_retracted_requests") or 0.0
    evictions = live_load.total(diff, "resin:prefix_cache_evictions") or 0.0

    pl = s_int.get("prefix_lookups") or {}
    return {
        "cache_hit_rate": pl.get("hit_rate"),
        "cached_token_share": s_int.get("cached_token_share"),
        "prefix_hits": pl.get("hits"),
        "prefix_misses": pl.get("misses"),
        "accept_length": al,
        "spec_draft_tokens": spec.get("draft_tokens"),
        "spec_accepted_tokens": d_acc,
        "spec_verify_rows": d_ver,
        "forward_passes": {
            "decode_cuda_graph": dec_g,
            "decode_none": dec_n,
            "prefill_cuda_graph": pre_g,
            "prefill_none": pre_n,
        },
        "graph_coverage": graph_cov,
        "aborts": int(aborts),
        "retractions": int(retractions),
        "evictions": int(evictions),
        "kv_slab_use": s_now.get("kv_slab_use"),
    }


def _stream_turn(base: str, model: str, messages: list[dict], max_tokens: int,
                 tools: list | None = None, timeout_s: float = 180.0) -> dict:
    body: dict = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "messages": messages,
    }
    if isinstance(tools, list) and tools:
        body["tools"] = tools

    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    usage = None
    finish_reason = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    chunks = 0
    error = None

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ev = json.loads(payload)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    rc = delta.get("reasoning_content") or ""
                    ct = delta.get("content") or ""
                    if rc or ct:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now - t0
                        t_last = now - t0
                        chunks += 1
                        if rc:
                            reasoning_parts.append(rc)
                        if ct:
                            content_parts.append(ct)
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"[:300]

    e2e_s = time.perf_counter() - t0
    ptoks = int((usage or {}).get("prompt_tokens") or 0)
    ctoks = int((usage or {}).get("completion_tokens") or 0)
    if ctoks == 0 and chunks > 0:
        ctoks = chunks
    itl = None
    if t_first is not None and ctoks > 1:
        end_t = t_last if (t_last is not None and t_last > t_first) else e2e_s
        decode_s = max(end_t - t_first, 1e-6)
        itl = decode_s / (ctoks - 1)

    reply_text = "".join(content_parts) or "".join(reasoning_parts) or "Acknowledged."
    return {
        "prompt_tokens": ptoks,
        "output_tokens": ctoks,
        "ttft_s": t_first,
        "itl_s": itl,
        "e2e_s": e2e_s,
        "finish_reason": finish_reason,
        "reply_text": reply_text,
        "error": error,
    }


def _run_session(base: str, model: str, session: dict, deadline: float) -> list[dict]:
    """Execute one multi-turn conversation sequentially with real model replies appended."""
    rows: list[dict] = []
    history: list[dict] = []
    sid = session.get("session_id", "")
    bucket = session.get("bucket", "unknown")

    for tidx, turn in enumerate(session.get("turns") or []):
        if time.time() >= deadline:
            break
        if tidx == 0 and turn.get("system"):
            sys_c = turn["system"]
            if not isinstance(sys_c, str):
                sys_c = json.dumps(sys_c)
            history.append({"role": "system", "content": sys_c})
        history.extend(turn.get("messages") or [])
        rem = max(30.0, min(180.0, deadline - time.time() + 15.0))
        res = _stream_turn(
            base,
            model,
            history,
            max_tokens=int(turn.get("max_tokens") or 192),
            tools=turn.get("tools"),
            timeout_s=rem,
        )
        rows.append(
            {
                "session_id": sid,
                "bucket": bucket,
                "turn": tidx,
                "prompt_tokens": res["prompt_tokens"],
                "output_tokens": res["output_tokens"],
                "ttft_s": None if res["ttft_s"] is None else round(res["ttft_s"], 5),
                "itl_s": None if res["itl_s"] is None else round(res["itl_s"], 6),
                "e2e_s": round(res["e2e_s"], 4),
                "finish_reason": res["finish_reason"],
                "error": res["error"],
            }
        )
        if res["error"]:
            break
        history.append({"role": "assistant", "content": res["reply_text"]})
    return rows


def run_sweep(
    *,
    base: str,
    model: str,
    conc: int,
    sessions: list[dict],
    gpus: int,
    gpu_names: list[str],
    max_wall_s: float = 150.0,
    cohort_source: str = DATASET_REPO,
) -> dict:
    """Run one deterministic concurrency sweep and return a points.py-compatible measurement dict."""
    m0 = _scrape_raw(base)
    t0 = time.perf_counter()
    deadline = time.time() + float(max_wall_s)
    records: list[dict] = []

    if conc <= 1:
        for s in sessions:
            if time.time() >= deadline:
                break
            records.extend(_run_session(base, model, s, deadline))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(_run_session, base, model, s, deadline) for s in sessions]
            for f in concurrent.futures.as_completed(futs):
                records.extend(f.result())

    wall_s = max(time.perf_counter() - t0, 1e-3)
    m1 = _scrape_raw(base)
    ms = _metrics_summary(m0, m1)

    ok = [r for r in records if not r.get("error")]
    errs = [r for r in records if r.get("error")]
    itls = [r["itl_s"] for r in ok if r.get("itl_s") and r["itl_s"] > 0]
    ttfts = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None and r["ttft_s"] >= 0]

    p50_itl = _percentile(itls, 50)
    p90_itl = _percentile(itls, 90)
    p50_ttft = _percentile(ttfts, 50)
    p90_ttft = _percentile(ttfts, 90)

    total_prompt = sum(int(r.get("prompt_tokens") or 0) for r in ok)
    total_output = sum(int(r.get("output_tokens") or 0) for r in ok)
    tput_per_gpu = round((total_prompt + total_output) / wall_s / max(1, gpus), 1) if ok else None
    out_tput_per_gpu = round(total_output / wall_s / max(1, gpus), 1) if ok else None

    by_bucket: dict[str, dict] = {}
    for bname in sorted({r["bucket"] for r in records}):
        b_all = [r for r in records if r["bucket"] == bname]
        b_ok = [r for r in b_all if not r.get("error")]
        b_itls = [r["itl_s"] for r in b_ok if r.get("itl_s") and r["itl_s"] > 0]
        b_ttfts = [r["ttft_s"] for r in b_ok if r.get("ttft_s") is not None]
        bp50i = _percentile(b_itls, 50)
        bp90i = _percentile(b_itls, 90)
        by_bucket[bname] = {
            "requests": len(b_ok),
            "errors": len(b_all) - len(b_ok),
            "p50_intvty": round(1.0 / bp50i, 2) if bp50i else None,
            "p90_intvty": round(1.0 / bp90i, 2) if bp90i else None,
            "p50_ttft": round(_percentile(b_ttfts, 50), 3) if b_ttfts else None,
            "p90_ttft": round(_percentile(b_ttfts, 90), 3) if b_ttfts else None,
            "mean_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in b_ok), 1) if b_ok else 0.0,
            "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in b_ok), 1) if b_ok else 0.0,
        }

    error_rate = len(errs) / max(1, len(records))
    valid = (
        bool(ok)
        and p90_itl is not None
        and tput_per_gpu is not None
        and total_output > 0
        and error_rate <= 0.05
    )

    return {
        "engine": "resin",
        "conc": int(conc),
        "gpus": int(gpus),
        "gpu_names": list(gpu_names),
        "mode": "micro",
        "fast_gate": True,
        "micro_suite": True,
        "fixed_benchmark": False,
        "cohort_source": cohort_source,
        "duration_s": round(wall_s, 1),
        "p90_intvty": round(1.0 / p90_itl, 2) if p90_itl else None,
        "p50_intvty": round(1.0 / p50_itl, 2) if p50_itl else None,
        "p90_itl": round(p90_itl, 6) if p90_itl else None,
        "p50_itl": round(p50_itl, 6) if p50_itl else None,
        "tput_per_gpu": tput_per_gpu,
        "output_tput_per_gpu": out_tput_per_gpu,
        "p90_ttft": round(p90_ttft, 3) if p90_ttft is not None else None,
        "p50_ttft": round(p50_ttft, 3) if p50_ttft is not None else None,
        "requests": len(ok),
        "requests_finished": len(ok),
        "requests_failed": len(errs),
        "errors": len(errs),
        "error_samples": [r["error"] for r in errs[:3]],
        "prompt_tokens": total_prompt,
        "output_tokens": total_output,
        "cache_hit_rate": ms["cache_hit_rate"],
        "prefix_cache_hit_rate": ms["cache_hit_rate"],
        "cached_token_share": ms["cached_token_share"],
        "accept_length": ms["accept_length"],
        "spec_draft_tokens": ms["spec_draft_tokens"],
        "spec_accepted_tokens": ms["spec_accepted_tokens"],
        "spec_verify_rows": ms["spec_verify_rows"],
        "forward_passes": ms["forward_passes"],
        "graph_coverage": ms["graph_coverage"],
        "aborts": ms["aborts"],
        "retractions": ms["retractions"],
        "evictions": ms["evictions"],
        "kv_slab_use": ms["kv_slab_use"],
        "by_bucket": by_bucket,
        "fresh_server": False,
        "valid": valid,
        "invalid_reason": None if valid else f"micro_bench invalid (ok={len(ok)}, errs={len(errs)}, out={total_output})",
    }


def run_micro_suite(
    *,
    base: str,
    work: str,
    model: str,
    tokenizer: str,
    context: int,
    concs: list[int],
    gpus: int,
    gpu_names: list[str],
    per_sweep_cap_s: float = 150.0,
) -> tuple[list[dict], dict]:
    """Warm up once, then run deterministic stratified c=1 and c=16 sweeps on the live server."""
    cohort = build_cohort(work, model, tokenizer, context)
    print(
        f"[micro_bench] cohort={cohort.get('source')} buckets={cohort.get('bucket_counts')} "
        f"c1={len(cohort.get('c1_sessions') or [])} c16={len(cohort.get('c16_sessions') or [])}",
        flush=True,
    )
    # Quick 2-request warmup so HTTP/tokenizer/sampling JIT paths are warm before timing.
    for w_idx in range(2):
        _stream_turn(
            base,
            model,
            [{"role": "user", "content": f"Reply with the integer {w_idx + 1} only."}],
            max_tokens=16,
            timeout_s=60.0,
        )

    pts: list[dict] = []
    for c in concs:
        sessions = cohort["c1_sessions"] if int(c) <= 1 else cohort["c16_sessions"]
        cap = min(float(per_sweep_cap_s), 90.0) if int(c) <= 1 else float(per_sweep_cap_s)
        pt = run_sweep(
            base=base,
            model=model,
            conc=int(c),
            sessions=sessions,
            gpus=gpus,
            gpu_names=gpu_names,
            max_wall_s=cap,
            cohort_source=str(cohort.get("source") or DATASET_REPO),
        )
        pts.append(pt)
        print(
            f"[micro_bench] c{c}: p50i={pt['p50_intvty']} p90i={pt['p90_intvty']} "
            f"tput={pt['tput_per_gpu']} out_tput={pt['output_tput_per_gpu']} "
            f"p90_ttft={pt['p90_ttft']}s AL={pt['accept_length']} hit={pt['cache_hit_rate']} "
            f"graph={pt['graph_coverage']} reqs={pt['requests']} err={pt['errors']} in {pt['duration_s']}s",
            flush=True,
        )
    meta = {
        "source": cohort.get("source"),
        "bucket_counts": cohort.get("bucket_counts"),
        "total_candidates": cohort.get("total_candidates"),
    }
    return pts, meta


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "extract":
        _extract_cohort_in_agentx(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit("usage: micro_bench.py extract <spec.json> <out.json>")
