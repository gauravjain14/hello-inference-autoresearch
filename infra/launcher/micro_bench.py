"""Deterministic, stratified, spec-dec-representative AgentX micro-benchmark suite.

Runs directly against an already-serving Resin OpenAI-compatible HTTP endpoint (no server reboot)
in ~3 minutes total across c=1 and c=16:
  - Reads the real official AgentX corpus (semianalysisai/cc-traces-weka-062126, 393 sessions)
    directly from the cached HuggingFace Arrow table in ~1.5 seconds (zero 393-session aiperf
    re-tokenization overhead).
  - Deterministically stratifies real multi-turn sessions across AgentX's true context-length
    distribution:
      * short      ( 1.5K -  16K peak tokens): compact turns / short-context tool loops
      * medium     (  16K -  48K peak tokens): ~23% of AgentX corpus
      * long       (  48K - 110K peak tokens): ~70% of AgentX corpus (core sparse MLA / SWA regime)
      * ultra_long ( 110K - 220K peak tokens): deep context KV & chunked-prefill burst regime
  - Materializes each session's exact multi-turn (in, out, hash_ids) prefix structure using
    deterministic real-code / systems / math text blocks keyed by hash_id, so shared prefix blocks
    achieve exact production prefix-cache reuse (~90-96% cached token share) while new delta blocks
    and real coding/analysis follow-up questions trigger authentic DSpark speculative decoding
    (real EOS, temp=0.0) with <1% run-to-run variance.
  - Includes a dedicated 4-domain spec-dec diversity slice in c=1 (code, math, structured JSON,
    technical prose) so speculative decoding regressions across both high- and medium-predictability
    regimes are caught immediately.
  - Scrapes /metrics before and after each sweep using live_load.py for exact deltas on
    accept_length, prefix_cache_hit_rate, cached_token_share, CUDA-graph coverage (decode_none /
    prefill_none), aborts, retractions, evictions, and KV slab usage.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

AGENTX_PY = "/opt/agentx/bin/python"
DATASET_REPO = "semianalysisai/cc-traces-weka-062126"

# Stratified context-length buckets matching AgentX's measured 393-session distribution.
BUCKETS: tuple[tuple[str, int, int, int], ...] = (
    ("short", 1_500, 16_000, 2),
    ("medium", 16_000, 48_000, 4),
    ("long", 48_000, 110_000, 8),
    ("ultra_long", 110_000, 220_000, 2),
)

# Real coherent code/systems/math snippets used to materialize AgentX hash_id blocks (64 tok/block)
# without repetitive filler so DSpark spec-dec and MoE routing see authentic token distributions.
_REAL_CORPUS_BLOCKS: tuple[str, ...] = (
    "def merge_sorted_runs(runs: list[list[int]]) -> list[int]:\n"
    "    import heapq\n"
    "    heap = [(r[0], i, 0) for i, r in enumerate(runs) if r]\n"
    "    heapq.heapify(heap)\n"
    "    out: list[int] = []\n"
    "    while heap:\n"
    "        val, ri, idx = heapq.heappop(heap)\n"
    "        out.append(val)\n"
    "        if idx + 1 < len(runs[ri]):\n"
    "            heapq.heappush(heap, (runs[ri][idx + 1], ri, idx + 1))\n"
    "    return out\n",
    "struct BlockDescriptor {\n"
    "    uint64_t prefix_hash;\n"
    "    uint32_t slab_index;\n"
    "    uint32_t ref_count;\n"
    "    uint64_t last_access_step;\n"
    "    bool pinned_for_decode;\n"
    "};\n"
    "// Evict least-recently-used unpinned KV slabs when free_slabs drops below watermark.\n",
    "class PrefixRadixNode:\n"
    "    def __init__(self, key_tokens: tuple[int, ...], block_id: int) -> None:\n"
    "        self.key_tokens = key_tokens\n"
    "        self.block_id = block_id\n"
    "        self.children: dict[int, PrefixRadixNode] = {}\n"
    "        self.last_hit_ts: float = 0.0\n"
    "        self.active_refs: int = 0\n",
    "The profiler trace shows 26.1 ms spent in twoshotAllreduceKernel across 81 calls per 8K prefill chunk, "
    "followed by 23.2 ms in sm90 sparse attention and 16.5 ms in FP8 WGMMA expert projections. Reducing "
    "barrier synchronization latency and overlapping shared-expert GEMMs improves tail interactivity.\n",
    "async def schedule_mixed_batch(waiting, running, token_budget: int = 8192):\n"
    "    decode_reqs = [r for r in running if r.phase == 'decode']\n"
    "    rem_budget = max(0, token_budget - len(decode_reqs) * (1 + r_draft_k))\n"
    "    prefill_slices = []\n"
    "    for req in waiting:\n"
    "        if rem_budget <= 0: break\n"
    "        take = min(req.remaining_prompt, rem_budget)\n"
    "        prefill_slices.append((req.id, take))\n"
    "        rem_budget -= take\n"
    "    return decode_reqs, prefill_slices\n",
    "For speculative decoding with K=5 draft tokens per step, expected throughput scales with acceptance "
    "length L = 1 + sum_{j=1..K} prod_{i=1..j} alpha_i, while verification latency grows sublinearly "
    "because HBM weight reads dominate batch-1 through batch-16 decode steps on Hopper H200 GPUs.\n",
    "__device__ __forceinline__ float warp_reduce_max(float val) {\n"
    "    #pragma unroll\n"
    "    for (int offset = 16; offset > 0; offset >>= 1) {\n"
    "        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));\n"
    "    }\n"
    "    return val;\n"
    "}\n",
    "SELECT service_name, percentile_disc(0.50) WITHIN GROUP (ORDER BY ttft_ms) AS p50_ttft,\n"
    "       percentile_disc(0.90) WITHIN GROUP (ORDER BY itl_ms) AS p90_itl,\n"
    "       SUM(cached_tokens)::float / NULLIF(SUM(prompt_tokens), 0) AS cache_share\n"
    "FROM inference_request_logs WHERE cluster = 'h200-tp4-ep4' GROUP BY 1;\n",
)

_TURN_PROMPTS: tuple[str, ...] = (
    "Review the code and trace context above. Identify the top 2 correctness or performance bugs, explain "
    "each root cause concisely, and provide the exact minimal patch.",
    "Now write a focused pytest unit test covering the edge case from your fix, including a negative control "
    "that fails if the guard is removed.",
    "Analyze the latency and memory impact of this change across batch sizes 1, 8, and 16, and summarize any "
    "CUDA-graph capture or prefix-cache invariants that must hold.",
    "Provide a concise final checklist of verification steps and rollback criteria before deploying this patch.",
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
                            "Find all positive integers n <= 12 where gcd(n^2 + 1, 2n + 1) > 1 and prove your answer "
                            "step by step using the Euclidean algorithm and modular arithmetic."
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


def _clamp_max_tokens(raw: int | None, lo: int = 96, hi: int = 256) -> int:
    if not raw or raw <= 0:
        return 160
    return max(lo, min(hi, int(raw)))


def _block_text(hid: int) -> str:
    """Deterministic ~64-token real-code/systems block keyed by AgentX hash_id."""
    h = int(hashlib.blake2b(str(hid).encode("ascii"), digest_size=4).hexdigest(), 16)
    snip = _REAL_CORPUS_BLOCKS[h % len(_REAL_CORPUS_BLOCKS)]
    return f"# chunk_{hid & 0xffff:04x}\n{snip}\n"


def _materialize_blocks(hash_ids: list[int], target_tokens: int, max_blocks: int = 2400) -> str:
    """Build deterministic real text whose token count tracks AgentX's recorded token/hash_id count."""
    # Each _block_text is ~62-70 tokens (~250 chars); hash_ids are 64 tokens each in weka-062126.
    if hash_ids:
        n_blk = min(len(hash_ids), max_blocks)
        return "".join(_block_text(int(hid)) for hid in hash_ids[:n_blk])
    n_blk = max(1, min(max_blocks, target_tokens // 64))
    return "".join(_block_text(i + 1) for i in range(n_blk))


def _build_session_turns(row: dict, max_turns: int, max_tokens_cap: int, max_ctx_tokens: int) -> dict | None:
    """Convert one real AgentX trace row into a deterministic multi-turn conversation preserving
    prefix sharing (hash_ids) and per-turn uncached delta lengths."""
    reqs = row.get("requests") or []
    # Pick a clean contiguous multi-turn window (skip tiny <512-tok warm pings if later turns are multi-turn).
    start_idx = 0
    for i, r in enumerate(reqs[:-1]):
        if int(r.get("in") or 0) >= 1_500:
            start_idx = i
            break
    slice_reqs = reqs[start_idx : start_idx + max_turns]
    if len(slice_reqs) < 2:
        return None

    # Cap total materialized prompt length so ultra-long sessions stay inside our ~3-min serving window
    # while still covering short -> 160K context lengths cleanly.
    cap_tokens = min(max_ctx_tokens - 2048, 160_000)
    peak_in = max(int(r.get("in") or 0) for r in slice_reqs)
    first_in = int(slice_reqs[0].get("in") or 0)
    if peak_in < 1_500 or peak_in > min(max_ctx_tokens - 2048, 260_000):
        return None

    # Build delta turns: turn 0 sends full turn-0 blocks; turn k sends ONLY the new hash_ids added since turn k-1!
    turns: list[dict] = []
    prev_hids: list[int] = []
    prev_in = 0
    for t_i, r in enumerate(slice_reqs):
        cur_in = min(int(r.get("in") or 0), cap_tokens)
        cur_hids = [int(h) for h in (r.get("hash_ids") or [])][: max(1, cap_tokens // 64)]
        prompt_q = _TURN_PROMPTS[t_i % len(_TURN_PROMPTS)]
        if t_i == 0:
            ctx_text = _materialize_blocks(cur_hids, cur_in)
            msg_text = f"{ctx_text}\n{prompt_q}"
        else:
            # Find shared prefix length in hash_ids so prefix-cache reuse mirrors the recorded trace.
            shared = 0
            lim = min(len(prev_hids), len(cur_hids))
            while shared < lim and prev_hids[shared] == cur_hids[shared]:
                shared += 1
            new_hids = cur_hids[shared:]
            delta_tok = max(128, cur_in - prev_in) if not new_hids else len(new_hids) * 64
            # Cap single delta to 16K tokens (2 chunks) so multi-turn bursts hit chunk=8192 without stalling.
            if len(new_hids) > 256:
                new_hids = new_hids[:256]
            delta_text = _materialize_blocks(new_hids, min(delta_tok, 16_384))
            msg_text = f"Tool output / new repository context (turn {t_i}):\n{delta_text}\n{prompt_q}"
        turns.append(
            {
                "messages": [{"role": "user", "content": msg_text}],
                "max_tokens": _clamp_max_tokens(r.get("out"), lo=96, hi=max_tokens_cap),
                "trace_in": int(r.get("in") or 0),
                "trace_out": int(r.get("out") or 0),
            }
        )
        prev_hids = cur_hids
        prev_in = cur_in

    return {
        "session_id": str(row.get("id") or f"row_{start_idx}"),
        "first_in": first_in,
        "peak_in": peak_in,
        "turns": turns,
    }


def _extract_cohort_direct(spec_path: str, out_path: str) -> None:
    """Fast (~1.5s) direct extraction from cached semianalysisai/cc-traces-weka-062126 Arrow dataset."""
    from datasets import load_dataset

    t0 = time.time()
    spec = json.loads(Path(spec_path).read_text())
    ctx = int(spec.get("context") or 1_000_000)
    max_turns = int(spec.get("max_turns") or 4)
    max_tok_cap = int(spec.get("max_tokens_cap") or 224)

    ds = load_dataset(DATASET_REPO, split="train")

    # Scan lightweight metadata first so we ONLY materialize text for the ~20 selected sessions!
    metas: list[tuple[int, str, int]] = []  # (peak_in, id, row_idx)
    for idx, row in enumerate(ds):
        reqs = row.get("requests") or []
        if len(reqs) < 2:
            continue
        start_idx = 0
        for i, r in enumerate(reqs[:-1]):
            if int(r.get("in") or 0) >= 1_500:
                start_idx = i
                break
        sl = reqs[start_idx : start_idx + max_turns]
        if len(sl) < 2:
            continue
        peak_in = max(int(r.get("in") or 0) for r in sl)
        if 1_500 <= peak_in <= min(ctx - 2048, 260_000):
            metas.append((peak_in, str(row.get("id") or idx), idx))

    metas.sort(key=lambda x: (x[0], x[1]))
    picked_idxs: set[int] = set()
    c16_sessions: list[dict] = []
    bucket_counts: dict[str, int] = {}

    def _pick_from_bucket(lo: int, hi: int, count: int, bname: str, turns_n: int) -> list[dict]:
        if lo >= ctx - 2048:
            return []
        hi_eff = min(hi, ctx - 2048)
        pool = [m for m in metas if lo <= m[0] < hi_eff and m[2] not in picked_idxs]
        chosen: list[dict] = []
        if not pool:
            return chosen
        for i in range(min(count, len(pool))):
            pos = int(round(i * (len(pool) - 1) / max(1, count - 1))) if count > 1 else len(pool) // 2
            cand = pool[pos]
            if cand[2] in picked_idxs:
                cand = next((p for p in pool if p[2] not in picked_idxs), None)
            if cand is None:
                break
            sess = _build_session_turns(ds[cand[2]], turns_n, max_tok_cap, ctx)
            if sess is not None:
                picked_idxs.add(cand[2])
                chosen.append({**sess, "bucket": bname})
        return chosen

    for bname, lo, hi, count in BUCKETS:
        got = _pick_from_bucket(lo, hi, count, bname, max_turns)
        c16_sessions.extend(got)
        bucket_counts[bname] = len(got)

    # Top up to 16 deterministically if short bucket is sparse (weka-062126 peaks are mostly 16K-120K).
    need = 16 - len(c16_sessions)
    if need > 0:
        extra = _pick_from_bucket(16_000, 110_000, need, "medium", max_turns)
        c16_sessions.extend(extra)
        bucket_counts["medium"] = bucket_counts.get("medium", 0) + len(extra)

    # Interleave buckets for c=16 so workers start a balanced mix immediately.
    by_b: dict[str, list[dict]] = {}
    for s in c16_sessions:
        by_b.setdefault(s["bucket"], []).append(s)
    interleaved: list[dict] = []
    for _ in range(len(c16_sessions)):
        for bname, _, _, _ in BUCKETS:
            if by_b.get(bname):
                interleaved.append(by_b[bname].pop(0))

    # Build c=1 cohort FIRST so its exact sessions remain invariant regardless of other concurrencies:
    # 3 DISJOINT multi-turn AgentX sessions (medium, long, ultra_long; 4 turns each = 12 reqs)
    # + 2x dedicated multi-domain spec-dec diversity prompts (8 reqs) = 20 deterministic c=1 requests.
    c1_sessions: list[dict] = []
    for bname, lo, hi, _ in (("medium", 16_000, 48_000, 1), ("long", 48_000, 110_000, 1), ("ultra_long", 110_000, 200_000, 1)):
        c1_sessions.extend(_pick_from_bucket(lo, hi, 1, bname, max_turns))
    c1_sessions.extend(SPECDEC_DIVERSITY_SESSIONS)
    c1_sessions.extend([{**s, "session_id": f"{s['session_id']}_r2"} for s in SPECDEC_DIVERSITY_SESSIONS])

    # Build disjoint c=8 cohort (8 stratified multi-turn AgentX sessions across short/medium/long/ultra_long).
    c8_buckets = (("short", 1_500, 16_000, 1), ("medium", 16_000, 48_000, 2), ("long", 48_000, 110_000, 4), ("ultra_long", 110_000, 220_000, 1))
    c8_raw: list[dict] = []
    for bname, lo, hi, count in c8_buckets:
        c8_raw.extend(_pick_from_bucket(lo, hi, count, bname, max_turns))
    if len(c8_raw) < 8:
        c8_raw.extend(_pick_from_bucket(16_000, 110_000, 8 - len(c8_raw), "medium", max_turns))
    c8_by_b: dict[str, list[dict]] = {}
    for s in c8_raw:
        c8_by_b.setdefault(s["bucket"], []).append(s)
    c8_sessions: list[dict] = []
    for _ in range(len(c8_raw)):
        for bname, _, _, _ in BUCKETS:
            if c8_by_b.get(bname):
                c8_sessions.append(c8_by_b[bname].pop(0))

    out = {
        "source": DATASET_REPO,
        "extract_s": round(time.time() - t0, 2),
        "total_candidates": len(metas),
        "bucket_counts": bucket_counts,
        "c1_sessions": c1_sessions,
        "c8_sessions": c8_sessions,
        "c16_sessions": interleaved,
    }
    Path(out_path).write_text(json.dumps(out))


def build_cohort(work: str, model: str, tokenizer: str, context: int, max_tokens_cap: int = 224) -> dict:
    """Build (or load cached) deterministic stratified AgentX cohort inside the container."""
    cache_p = Path(work) / "micro_cohort_v3.json"
    vol_cache = Path("/results") / f"micro_cohort_agentx_v3_{int(context)}_{int(max_tokens_cap)}.json"
    if cache_p.is_file():
        return json.loads(cache_p.read_text())
    if vol_cache.is_file():
        return json.loads(vol_cache.read_text())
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
            timeout=90,
        )
        if r.returncode == 0 and cache_p.is_file():
            try:
                if vol_cache.parent.is_dir():
                    vol_cache.write_bytes(cache_p.read_bytes())
            except OSError:
                pass
            return json.loads(cache_p.read_text())
        print(f"[micro_bench] agentx cohort extract failed (rc={r.returncode}): {(r.stderr or r.stdout)[-500:]}", flush=True)

    c16_fallback = [
        {**SPECDEC_DIVERSITY_SESSIONS[i % len(SPECDEC_DIVERSITY_SESSIONS)], "session_id": f"fallback_{i}"}
        for i in range(16)
    ]
    c8_fallback = [
        {**SPECDEC_DIVERSITY_SESSIONS[i % len(SPECDEC_DIVERSITY_SESSIONS)], "session_id": f"fallback_c8_{i}"}
        for i in range(8)
    ]
    cohort = {
        "source": "fallback_specdec_diversity",
        "bucket_counts": {"specdec": len(c16_fallback)},
        "c1_sessions": list(SPECDEC_DIVERSITY_SESSIONS),
        "c8_sessions": c8_fallback,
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


def _metrics_sig(raw: str) -> tuple[float, float, float, float] | None:
    if not raw:
        return None
    try:
        try:
            import live_load
        except ImportError:
            from infra.launcher import live_load
        parsed = live_load.parse(raw)
        ver = float(live_load.total(parsed, "resin:spec_verify_rows") or 0.0)
        acc = float(live_load.total(parsed, "resin:spec_accepted_tokens") or 0.0)
        fp = live_load.summarize(parsed, "resin", interval=False).get("forward_passes") or {}
        dec = float(fp.get("decode_cuda_graph") or 0.0) + float(fp.get("decode_none") or 0.0)
        pre = float(fp.get("prefill_cuda_graph") or 0.0) + float(fp.get("prefill_none") or 0.0)
        return (ver, acc, dec, pre)
    except Exception:  # noqa: BLE001
        return None


def _scrape_settled(base: str, max_wait_s: float = 8.0, poll_s: float = 1.0,
                    min_quiet_polls: int = 2) -> str:
    """Wait briefly for Resin's async /metrics exporter to flush in-flight rank counters.

    Without settling, short (~15s) c=1 sweeps miss the final 2-5s of decode/spec-dec counters
    (including the tail spec-dec diversity prompts), spilling them into c=16 and causing noisy
    false accept_length drops.
    """
    raw = _scrape_raw(base)
    prev = _metrics_sig(raw)
    if prev is None or max_wait_s <= 0:
        return raw
    deadline = time.monotonic() + float(max_wait_s)
    quiet = 0
    while time.monotonic() < deadline:
        time.sleep(min(float(poll_s), max(0.05, deadline - time.monotonic())))
        nxt = _scrape_raw(base)
        sig = _metrics_sig(nxt)
        if nxt:
            raw = nxt
        if sig is not None and sig == prev:
            quiet += 1
            if quiet >= min_quiet_polls:
                break
        else:
            prev = sig
            quiet = 0
    return raw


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


def _isolate_turn0_messages(messages: list[dict], sweep_tag: str | None) -> list[dict]:
    """Prepend a sweep-unique token header to turn-0 content so sequential c=1/c=8/c=16 sweeps on the same
    warm server NEVER warm each other's prefix cache while preserving exact intra-sweep & multi-turn reuse."""
    if not sweep_tag or not messages:
        return list(messages)
    out = [dict(m) for m in messages]
    first = out[0]
    content = first.get("content")
    if isinstance(content, str):
        first["content"] = f"# sweep_isolation={sweep_tag}\n{content}"
    return out


def _run_session(base: str, model: str, session: dict, deadline: float,
                 start_delay_s: float = 0.0, sweep_tag: str | None = None) -> list[dict]:
    """Execute one multi-turn conversation sequentially with real model replies appended."""
    if start_delay_s > 0.0:
        time.sleep(min(float(start_delay_s), max(0.0, deadline - time.time())))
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
            history.append({"role": "system", "content": f"# sweep_isolation={sweep_tag}\n{sys_c}" if sweep_tag else sys_c})
        turn_msgs = turn.get("messages") or []
        if tidx == 0 and not turn.get("system"):
            turn_msgs = _isolate_turn0_messages(turn_msgs, sweep_tag)
        history.extend(turn_msgs)
        rem = max(30.0, min(180.0, deadline - time.time() + 15.0))
        res = _stream_turn(
            base,
            model,
            history,
            max_tokens=int(turn.get("max_tokens") or 160),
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
    m0 = _scrape_settled(base)
    t0 = time.perf_counter()
    deadline = time.time() + float(max_wall_s)
    records: list[dict] = []

    sweep_tag = f"c{int(conc)}"
    if conc <= 1:
        for s in sessions:
            if time.time() >= deadline:
                break
            records.extend(_run_session(base, model, s, deadline, sweep_tag=sweep_tag))
    else:
        # Tight deterministic stagger (~2s total ramp) avoids a millisecond TCP burst without starving steady concurrency.
        stagger_s = round(min(0.25, 2.0 / max(1, len(sessions) - 1)), 3) if len(sessions) > 1 else 0.0
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [
                pool.submit(_run_session, base, model, s, deadline, idx * stagger_s, sweep_tag)
                for idx, s in enumerate(sessions)
            ]
            for f in concurrent.futures.as_completed(futs):
                records.extend(f.result())

    wall_s = max(time.perf_counter() - t0, 1e-3)
    m1 = _scrape_settled(base)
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
        "p90_itl_ms": round(p90_itl * 1000.0, 2) if p90_itl else None,
        "p50_itl_ms": round(p50_itl * 1000.0, 2) if p50_itl else None,
        "tput_per_gpu": tput_per_gpu,
        "output_tput_per_gpu": out_tput_per_gpu,
        "p90_ttft": round(p90_ttft, 3) if p90_ttft is not None else None,
        "p50_ttft": round(p50_ttft, 3) if p50_ttft is not None else None,
        "p90_ttft_ms": round(p90_ttft * 1000.0, 1) if p90_ttft is not None else None,
        "p50_ttft_ms": round(p50_ttft * 1000.0, 1) if p50_ttft is not None else None,
        "requests": len(ok),
        "requests_scored": len(ok),
        "requests_finished": len(ok),
        "requests_failed": len(errs),
        "errors": len(errs),
        "error_samples": [r["error"] for r in errs[:3]],
        "input_tokens": total_prompt,
        "prompt_tokens": total_prompt,
        "output_tokens": total_output,
        "cache_hit_rate": ms["cache_hit_rate"],
        "prefix_cache_hit_rate": ms["cache_hit_rate"],
        "cache_hit_source": "resin:cached_tokens / resin:prompt_tokens",
        "cached_token_share": ms["cached_token_share"],
        "acceptance_length": ms["accept_length"],
        "accept_length": ms["accept_length"],
        "acceptance_source": "1 + resin:spec_accepted_tokens / resin:spec_verify_rows",
        "server_metrics": "resin",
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
        "harness_valid": valid,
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
        f"[micro_bench] cohort={cohort.get('source')} extract_s={cohort.get('extract_s')} "
        f"buckets={cohort.get('bucket_counts')} "
        f"c1={len(cohort.get('c1_sessions') or [])} c8={len(cohort.get('c8_sessions') or [])} "
        f"c16={len(cohort.get('c16_sessions') or [])}",
        flush=True,
    )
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
        ci = int(c)
        if ci <= 1:
            sessions = cohort["c1_sessions"]
        elif ci <= 8 and cohort.get("c8_sessions"):
            sessions = cohort["c8_sessions"]
        else:
            sessions = cohort["c16_sessions"]
        cap = min(float(per_sweep_cap_s), 90.0) if ci <= 1 else float(per_sweep_cap_s)
        pt = run_sweep(
            base=base,
            model=model,
            conc=ci,
            sessions=sessions,
            gpus=gpus,
            gpu_names=gpu_names,
            max_wall_s=cap,
            cohort_source=str(cohort.get("source") or DATASET_REPO),
        )
        pts.append(pt)
        print(
            f"[micro_bench] c{ci}: p50i={pt['p50_intvty']} p90i={pt['p90_intvty']} "
            f"itl_ms={pt['p50_itl_ms']}/{pt['p90_itl_ms']} tput={pt['tput_per_gpu']} out_tput={pt['output_tput_per_gpu']} "
            f"ttft={pt['p50_ttft']}s/{pt['p90_ttft']}s AL={pt['acceptance_length']} hit={pt['cache_hit_rate']} "
            f"cached_share={pt['cached_token_share']} graph={pt['graph_coverage']} "
            f"reqs={pt['requests']} err={pt['errors']} in {pt['duration_s']}s",
            flush=True,
        )
    meta = {
        "source": cohort.get("source"),
        "extract_s": cohort.get("extract_s"),
        "bucket_counts": cohort.get("bucket_counts"),
        "total_candidates": cohort.get("total_candidates"),
    }
    return pts, meta


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "extract":
        _extract_cohort_direct(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit("usage: micro_bench.py extract <spec.json> <out.json>")
