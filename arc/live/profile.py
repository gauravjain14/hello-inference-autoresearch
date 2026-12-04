"""A workload profile: what a trace's traffic looks like, in numbers only (docs/live_loop.md, section 1).

The same function profiles a user's uploaded trace (static mode) and a window of live capture (live mode, its trace
made by lane L1's converter), so both are compared in one schema. A live window also has the engine's own request
records; they add what a trace can't hold: requests in flight, and the engine and settings that served them.

A profile projects into the two workload schemas that exist: the spec's (`spec.Workload(kind="trace")`, for a
re-run) and the planner's (`planner.workload.from_trace`, the same per-request reading).
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import statistics

from arc.planner.workload import BLOCK_TOKENS, trace_requests

SCHEMA = 1
# The sample kept per dimension for the drift test: evenly spaced order statistics, so the stored distribution is the
# window's own within 1/(2 * SAMPLE) in KS distance; with SAMPLE = 512 that is 0.001, far below any material shift.
SAMPLE = 512
# Requests in flight round up to these points (the AgentX concurrency grid, powers of two) for a re-run's spec.
MAX_CONC = 1024
DIMS = ("prompt_tokens", "output_tokens", "uncached_tokens", "reuse_share", "think_s", "start_gap_s", "inflight")


def _q(xs: list[float], q: float) -> float:
    k = (len(xs) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summary(values: list[float]) -> dict:
    """n, quantiles and mean of one dimension, plus its sample (the drift test's input)."""
    xs = sorted(float(v) for v in values)
    n = len(xs)
    if not n:
        return {"n": 0}
    sample = xs if n <= SAMPLE else [xs[min(n - 1, int((i + 0.5) * n / SAMPLE))] for i in range(SAMPLE)]
    return {"n": n, "p10": _q(xs, 0.10), "p50": _q(xs, 0.50), "p90": _q(xs, 0.90), "p99": _q(xs, 0.99),
            "mean": statistics.fmean(xs), "sample": sample}


def _conc_point(x: float) -> int:
    return min(MAX_CONC, 1 << max(0, math.ceil(math.log2(max(1.0, x)))))


def trace_sha256(rows: list[dict]) -> str:
    return hashlib.sha256("\n".join(json.dumps(r, sort_keys=True) for r in rows).encode()).hexdigest()


def build(trace: list[dict], *, source: str, records: list[dict] | None = None, window: dict | None = None,
          rejected: dict | None = None, excluded: dict | None = None, content_captured: bool = False,
          envelope: dict | None = None, block: int = BLOCK_TOKENS) -> dict:
    """The profile of a trace (mooncake rows). `records`: the engine's request records behind a live window (in
    flight, engine, settings). `envelope`: what the deployed engine was measured on ({"max_prompt", "conc"}), which
    defines the long-context share."""
    reqs, no_length = trace_requests(trace, block)
    _engine_reuse(reqs, records or [])
    prompt = [q["input"] for q in reqs]
    output = [q["output"] for q in reqs]
    uncached = [q["input"] - q["reused"] for q in reqs]
    starts = sorted(q["start_s"] for q in reqs if q["start_s"] is not None)
    think = [q["think_s"] for q in reqs if q["think_s"] is not None]
    sessions = len({q["session"] for q in reqs if q["session"] is not None}) or len(starts)
    tin, tout = sum(prompt), sum(output)
    inflight = in_flight(records or [])
    dims = {"prompt_tokens": summary(prompt), "output_tokens": summary(output), "uncached_tokens": summary(uncached),
            "reuse_share": summary([q["reused"] / q["input"] for q in reqs if q["input"]]),
            "think_s": summary(think), "start_gap_s": summary([b - a for a, b in zip(starts, starts[1:])]),
            "inflight": summary(inflight)}
    span = (window or {}).get("t1", 0) - (window or {}).get("t0", 0)
    closed = len(think) >= len(reqs) / 2 if reqs else False  # most requests continue a session: a closed loop
    hist: dict[str, float] = {}
    for x in prompt:
        b = f"<={1 << max(0, math.ceil(math.log2(max(1, x))))}"
        hist[b] = hist.get(b, 0) + 1 / len(prompt)
    long = None
    if envelope and envelope.get("max_prompt") and prompt:
        long = {"boundary": int(envelope["max_prompt"]),
                "share": sum(1 for x in prompt if x > envelope["max_prompt"]) / len(prompt)}
    engines = sorted({(r.get("engine_commit"), r.get("settings_id")) for r in records or []}, key=str)
    conc = sorted({_conc_point(dims["inflight"]["p50"]), _conc_point(dims["inflight"]["p90"])}) if inflight else None
    return {
        "schema": SCHEMA, "source": source, "window": window, "requests": len(reqs), "sessions": sessions,
        "rejected": dict(rejected or {}), "excluded": dict(excluded or {}), "no_length_rows": no_length,
        "content_captured": content_captured, "dims": dims,
        "prefix_reuse": (sum(prompt) - sum(uncached)) / tin if tin else 0.0,
        "arrival": {"kind": "closed" if closed else "open", "sessions": sessions,
                    "turns_per_session": len(reqs) / sessions if sessions else None,
                    "rate_per_s": len(reqs) / span if span > 0 else None},
        "prefill_decode_ratio": sum(uncached) / tout if tout else None,
        "context_hist": hist, "long_context": long,
        "engine": [{"commit": c, "settings_id": s} for c, s in engines],
        "shape": {"isl": statistics.fmean(prompt) if prompt else None,
                  "osl": statistics.fmean(output) if output else None,
                  "think_s": statistics.fmean(think) if think else 0.0,
                  "prefix_hit": (tin - sum(uncached)) / tin if tin else 0.0},
        "conc": conc, "trace_sha256": trace_sha256(trace),
    }


def _engine_reuse(reqs: list[dict], records: list[dict]) -> None:
    """A live window's reuse comes from the engine's own records (reused_prefix_tokens: what earlier requests of the
    whole process sent), not from the window's trace, which can't see the turns before the window began and would
    count every cut session's next turn as all new. Rows and records pair in arrival order (the converter's order);
    a row whose record doesn't match its length keeps the trace's own reading."""
    recs = sorted(records, key=lambda r: r["arrived_at"])
    if len(recs) != len(reqs):
        return
    for q, r in zip(reqs, recs):
        if r.get("reused_prefix_tokens") is not None and r["prompt_tokens"] == q["input"]:
            q["reused"] = min(q["input"], int(r["reused_prefix_tokens"]))


def in_flight(records: list[dict]) -> list[int]:
    """Requests in flight across the whole deployment at each request's arrival, itself included, from the records'
    own arrival and duration (in_flight_at_arrival counts one replica only)."""
    starts = sorted(r["arrived_at"] for r in records)
    ends = sorted(r["arrived_at"] + r["e2e_s"] for r in records)
    return [bisect.bisect_right(starts, r["arrived_at"]) - bisect.bisect_right(ends, r["arrived_at"])
            for r in records]


def spec_workload(profile: dict, trace_file: str, *, mode: str = "fast", conc: list[int] | None = None,
                  trace_name: str | None = None):
    """The profile as a run's workload input: the trace it was built from, replayed at the concurrency points the
    live traffic ran at (or the ones given)."""
    from arc.spec import Workload
    return Workload(kind="trace", mode=mode, conc=list(conc or profile.get("conc") or [8]), trace_file=trace_file,
                    turns="whole" if profile.get("source") == "live" else "auto",  # captured rows hold whole prompts
                    trace_name=trace_name or f"live profile {profile.get('id') or profile['trace_sha256'][:12]}")


def public(profile: dict) -> dict:
    """The profile without its samples (what alerts and proposals carry; the samples stay in the `live` record)."""
    return {**profile, "dims": {k: {kk: vv for kk, vv in d.items() if kk != "sample"}
                                for k, d in profile["dims"].items()}}


def finding(profile: dict, run: str, sha: str, *, previous: str | None = None, sample: bool = False):
    """The profile as a KB measurement (arc/kb): its evidence is the `live` ledger record that holds it, and a newer
    version of the same live run's profile supersedes the older one. A dry run's is marked sample (never stored)."""
    from arc import kb
    p = public(profile)
    s = p["shape"]
    window = p.get("window") or {}
    return kb.Finding(
        id=f"workload-profile:{run}:{p.get('id')}", kind="measurement", date=_date(window.get("t1")),
        claim=(f"{p['source']} traffic of {run}: {p['requests']:,} requests, prompts {s['isl'] or 0:,.0f} tokens and "
               f"outputs {s['osl'] or 0:,.0f} on average, {s['prefix_hit']:.0%} of prompt tokens reused, "
               f"{p['arrival']['kind']} loop"),
        scope={"workload": f"live:{run}"}, evidence=[{"kind": "ledger", "run": run, "stream": "live", "sha": sha}],
        confidence="medium", measured_by=f"live run {run}", topics=["workload"], structured={"profile": p},
        supersedes=[previous] if previous else [], sample=sample)


def _date(t) -> str:
    import time
    return time.strftime("%Y-%m-%d", time.localtime(t if isinstance(t, (int, float)) else None))


def from_aiperf(lines: list, block: int = BLOCK_TOKENS) -> tuple[list[dict], list[dict], int]:
    """The trace a measured replay actually sent, from aiperf's per-record export (profile_export.jsonl, the file
    infra/launcher/points.py scores): the reference profile of an engine is the traffic it was measured on, whatever
    the workload kind (AgentX's corpus included). Returns (trace rows, timing records for build(), skipped).

    Only the scored window counts (profiling phase, not cancelled, no error). A conversation's later turn gets its
    `delay` (start minus the previous turn's end) and the hash ids of the previous prompt's whole blocks, up to its
    own length: an agentic turn resends the previous prompt, and the engine counts reuse against earlier prompts only
    (reused_prefix_tokens), not the replies. That a turn extends the previous prompt is an assumption about the
    corpus, not a measurement (a turn after context compaction reuses less)."""
    reqs, skipped = [], 0
    for r in lines:
        md = r.get("metadata") if isinstance(r, dict) else None
        if not isinstance(md, dict) or md.get("benchmark_phase") != "profiling" or md.get("was_cancelled") \
                or r.get("error"):
            skipped += 1
            continue
        m = r.get("metrics") or {}
        n_in, n_out = (m[k].get("value") if isinstance(m.get(k), dict) else m.get(k)
                       for k in ("input_sequence_length", "output_sequence_length"))
        t0, t1 = md.get("request_start_ns"), md.get("request_end_ns")
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0
                   for x in (n_in, n_out, t0, t1)) or t1 < t0:
            skipped += 1
            continue
        # one play of a conversation: a corpus shorter than the run is played again, which continues nothing
        reqs.append((t0, t1, str(md.get("x_correlation_id") or md.get("conversation_id")), int(n_in), int(n_out)))
    reqs.sort()
    rows, last, next_id = [], {}, 0
    start = reqs[0][0] if reqs else 0
    for t0, t1, conv, n_in, n_out in reqs:
        prev = last.get(conv)
        keep = min(prev[1], n_in) // block if prev else 0
        ids = prev[3][:keep] if prev else []
        new = math.ceil(n_in / block) - len(ids)
        ids = ids + list(range(next_id, next_id + new))
        next_id += new
        row = {"session_id": conv, "input_length": n_in, "output_length": n_out, "hash_ids": ids}
        row.update({"delay": round((t0 - prev[0]) / 1e6, 3)} if prev else {"timestamp": round((t0 - start) / 1e6, 3)})
        rows.append(row)
        last[conv] = (t1, n_in, n_out, ids)
    timing = [{"arrived_at": t0 / 1e9, "e2e_s": (t1 - t0) / 1e9} for t0, t1, *_ in reqs]
    return rows, timing, skipped
