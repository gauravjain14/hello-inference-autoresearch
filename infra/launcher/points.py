"""AgentX / aiperf artifacts -> one Pareto point (stdlib only).

The headline metrics (tput_per_gpu, p90_intvty, p90_ttft, duration_s, requests) come from the lead's
arc/agentx_metrics.py (mounted into the containers as agentx_metrics.py), which reproduces the published InferenceX
c16 point; this module adds the accounting around it (errors, context overflows, trace selection, validity).
The fallback below, used only when that module or the aggregate file is missing, follows InferenceX as well:

InferenceX (third_party/InferenceX/inferencex-e2e/infx/results/agentic): records are the profiling-phase rows of
profile_export.jsonl without an error; p90_intvty = 1 / p90(per-record inter_token_latency); tput_per_gpu =
(sum input + sum output tokens) / (last request end - first request start) / GPUs; percentiles linearly interpolated.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path


def percentile(data: list[float], p: float) -> float:
    if not data:
        return 0.0
    s = sorted(data)
    k = (len(s) - 1) * (p / 100)
    f = int(k)
    c = f + 1
    if c >= len(s):
        return s[f]
    return s[f] + (k - f) * (s[c] - s[f])


def _val(rec: dict, key: str):
    m = rec.get("metrics", {}).get(key)
    return m.get("value") if isinstance(m, dict) else m


def _floats(records: list[dict], key: str) -> list[float]:
    out = []
    for r in records:
        try:
            v = float(_val(r, key))
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            out.append(v)
    return out


def load_records(jsonl: Path) -> tuple[list[dict], dict]:
    # Errors count in the measured (profiling) phase only, as aiperf's own records manager and InferenceX count them.
    # AgentX's warmup replays trajectories with max_tokens=1; a reply whose one token is not content (a reasoning
    # or special token) is recorded with an error there. Those are kept, labelled, as warmup_errors on both engines.
    recs, acc = [], {"total": 0, "warmup": 0, "errors": 0, "error_kinds": {}, "context_overflow": 0,
                     "warmup_errors": 0, "warmup_error_kinds": {}, "warmup_first_ns": None, "warmup_last_ns": None}
    for line in jsonl.read_text().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        acc["total"] += 1
        phase = obj.get("metadata", {}).get("benchmark_phase")
        warm = phase is not None and phase != "profiling"
        err = obj.get("error")
        if warm:
            acc["warmup"] += 1
            md = obj.get("metadata", {})
            for k, key, pick in (("warmup_first_ns", "request_start_ns", min), ("warmup_last_ns", "request_end_ns", max)):
                v = md.get(key)
                if v:
                    acc[k] = int(v) if acc[k] is None else pick(acc[k], int(v))
        if err:
            msg = json.dumps(err) if not isinstance(err, str) else err
            kind = (msg.splitlines()[0].split(":", 1)[0] or "unknown")[:80]
            if isinstance(err, dict) and err.get("type"):
                kind = str(err["type"])[:80]
            count, kinds = ("warmup_errors", "warmup_error_kinds") if warm else ("errors", "error_kinds")
            acc[count] += 1
            acc[kinds][kind] = acc[kinds].get(kind, 0) + 1
            if any(s in msg.lower() for s in ("context length", "maximum context", "context_length_exceeded",
                                               "prompt is too long")):
                acc["context_overflow"] += 1
        if obj.get("request", {}).get("context_overflow") or obj.get("metadata", {}).get("context_overflow_skip"):
            acc["context_overflow"] += 1
        if err or warm:
            continue
        recs.append(obj)
    return recs, acc


def cache_hit_rate(recs: list[dict]) -> float | None:
    """Prompt tokens served from the prefix cache over all prompt tokens, as the engine reports them in each reply's
    usage (usage_prompt_cache_read_tokens). None when no reply reports it."""
    read = _floats(recs, "usage_prompt_cache_read_tokens")
    prompt = sum(_floats(recs, "usage_prompt_tokens"))
    return round(sum(read) / prompt, 4) if read and prompt else None


def peak_per_s(times_ms: list[float]) -> int:
    """The most arrivals inside any one-second window (as arc/trace_schema.py counts a trace's; this module runs in the
    containers, which do not carry arc)."""
    t, best, i = sorted(times_ms), 0, 0
    for j in range(len(t)):
        while t[j] - t[i] >= 1000:
            i += 1
        best = max(best, j - i + 1)
    return best


def _ks(a: list[float], b: list[float]) -> float:
    """Two-sample Kolmogorov-Smirnov distance: the largest gap between the two empirical CDFs."""
    a, b, i, j, d = sorted(a), sorted(b), 0, 0, 0.0
    while i < len(a) and j < len(b):
        x = min(a[i], b[j])
        while i < len(a) and a[i] <= x:
            i += 1
        while j < len(b) and b[j] <= x:
            j += 1
        d = max(d, abs(i / len(a) - j / len(b)))
    return d


def arrival(jsonl: Path, schedule: Path, tol: float, cut_s: float | None = None) -> dict:
    """How closely a timestamp replay sent each session's first request at its trace time. Both clocks are anchored
    at their first request (aiperf shifts the trace to start at 0). ks: the largest share of requests sent early or
    late at any instant; lag: each request's send offset minus its trace offset, matched by rank. Later turns are left
    out: aiperf sends them after the previous turn returns, so their time also holds the engine's service time.
    cut_s: the replay was cut there (workload.duration_s), so only the trace's requests before it were due."""
    want, seen = [], set()
    for ln in schedule.read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        sid = r.get("session_id")
        if (sid is None or sid not in seen) and r.get("timestamp") is not None:
            want.append(float(r["timestamp"]))
        seen.add(sid)
    sent = []
    for ln in jsonl.read_text().splitlines():
        if not ln.strip():
            continue
        md = json.loads(ln).get("metadata", {})
        if md.get("benchmark_phase", "profiling") == "profiling" and md.get("turn_index") in (0, None) \
                and md.get("request_start_ns"):
            sent.append(int(md["request_start_ns"]) / 1e6)
    if not want or not sent:
        return {"scheduled": len(want), "sent": len(sent), "ok": False, "why": "nothing to compare"}
    w0, s0 = min(want), min(sent)
    want = [round(t - w0, 3) for t in sorted(want)]  # to the microsecond: ns clocks read in ms carry float noise
    sent = [round(t - s0, 3) for t in sorted(sent)]
    if cut_s is not None:
        want = [t for t in want if t < cut_s * 1000]
    lag = sorted(abs(s - w) for s, w in zip(sent, want))
    ks = _ks(want, sent)
    return {"scheduled": len(want), "sent": len(sent), "ks": round(ks, 4), "tolerance": tol,
            "lag_ms_p50": round(percentile(lag, 50), 1), "lag_ms_p99": round(percentile(lag, 99), 1),
            "lag_ms_max": round(lag[-1], 1), "peak_rps_scheduled": float(peak_per_s(want)),
            "peak_rps_sent": float(peak_per_s(sent)), "ok": ks <= tol and len(sent) == len(want)}


def _metrics():
    try:
        import agentx_metrics  # in the containers (mounted from arc/agentx_metrics.py)
    except ImportError:
        from arc import agentx_metrics  # on the workstation
    return agentx_metrics


def point(artifact_dir: Path, *, engine: str, conc: int, gpus: int, mode: str, duration_s: int,
          gpu_names: list[str] | None = None, stdout: str = "", schedule: Path | None = None,
          arrival_tol: float = 0.01, arrival_cut_s: float | None = None) -> dict:
    """One Pareto point from an aiperf artifact dir (profile_export.jsonl), InferenceX's definitions. `schedule`: the
    trace of a timestamp replay, whose arrivals are checked (arrival()); a replay that strays past `arrival_tol` did
    not measure the trace's traffic and is not valid."""
    jsonl = artifact_dir / "profile_export.jsonl"
    if not jsonl.exists():
        hits = sorted(artifact_dir.rglob("profile_export.jsonl"))
        if not hits:
            return {"engine": engine, "conc": conc, "error": f"no profile_export.jsonl under {artifact_dir}",
                    "valid": False}
        jsonl = hits[0]
    recs, acc = load_records(jsonl)
    ttft = [v / 1000 for v in _floats(recs, "time_to_first_token") if v > 0]
    itl = [v / 1000 for v in _floats(recs, "inter_token_latency") if v > 0]
    isl = sum(int(v) for v in _floats(recs, "input_sequence_length"))
    osl = sum(int(v) for v in _floats(recs, "output_sequence_length"))
    starts = [int(r["metadata"]["request_start_ns"]) for r in recs if r.get("metadata", {}).get("request_start_ns")]
    ends = [int(r["metadata"]["request_end_ns"]) for r in recs if r.get("metadata", {}).get("request_end_ns")]
    span = (max(ends) - min(starts)) / 1e9 if starts and ends else 0.0
    p90_itl = percentile(itl, 90)
    core = None
    try:
        agentx_metrics = _metrics()
        if (jsonl.parent / "profile_export_aiperf.json").exists():
            core = agentx_metrics.point(jsonl.parent, gpus)
    except Exception as e:  # noqa: BLE001
        core = {"metrics_error": f"{type(e).__name__}: {e}"[:300]}
    out = {
        "engine": engine, "conc": conc, "gpus": gpus, "gpu_names": gpu_names or [], "mode": mode,
        "duration_s": duration_s,
        "p90_intvty": round(1.0 / p90_itl, 2) if p90_itl > 0 else None,
        "p50_intvty": round(1.0 / percentile(itl, 50), 2) if itl else None,
        "tput_per_gpu": round((isl + osl) / span / gpus, 1) if span > 0 else None,
        "output_tput_per_gpu": round(osl / span / gpus, 1) if span > 0 else None,
        "p90_ttft": round(percentile(ttft, 90), 3) if ttft else None,
        "p50_ttft": round(percentile(ttft, 50), 3) if ttft else None,
        "requests": len(recs), "errors": acc["errors"], "error_kinds": acc["error_kinds"],
        "context_overflow": acc["context_overflow"], "warmup_records": acc["warmup"],
        "warmup_errors": acc["warmup_errors"], "warmup_error_kinds": acc["warmup_error_kinds"],
        # how long the harness's warm-up took (first warm-up request sent to the last one back): the official-mode
        # allowance is measured from it (arc/orchestrator.py warmup_minutes)
        "warmup_s": round((acc["warmup_last_ns"] - acc["warmup_first_ns"]) / 1e9, 1)
        if acc["warmup_first_ns"] and acc["warmup_last_ns"] else None,
        "input_tokens": isl, "output_tokens": osl, "span_s": round(span, 1),
        # docs/benchmark_fixed.md's other numbers: ITL in ms (interactivity is its inverse), and the prompt tokens the
        # engine says it served from its prefix cache (None when the engine does not report it)
        "p50_itl_ms": round(1000 * percentile(itl, 50), 2) if itl else None,
        "p90_itl_ms": round(1000 * p90_itl, 2) if itl else None,
        "prefix_cache_hit_rate": cache_hit_rate(recs),
    }
    if core and core.get("tput_per_gpu") is not None:
        out.update({k: core[k] for k in ("tput_per_gpu", "p90_intvty", "p90_ttft", "p50_ttft", "p50_intvty", "p50_itl",
                                         "p90_itl", "output_tput_per_gpu", "cache_hit_rate", "cache_hit_source",
                                         "acceptance_length", "acceptance_source", "server_metrics") if k in core})
        out["requests_scored"] = core.get("requests")
        out["bench_duration_s"] = core.get("duration_s")
        out["metrics"] = "arc.agentx_metrics (InferenceX definitions, warmup and cancelled excluded)"
    elif core:
        out.update(core)
        out["metrics"] = "infra.launcher.points fallback"
    sel = re.search(r"weka trace selection \[[^\]]*\]: scanned ([\d,]+), rejected_by_maxctx ([\d,]+) "
                    r"\(--max-context-length=(\w+)\), eligible ([\d,]+), loaded ([\d,]+)", stdout)
    if sel:
        n = lambda s: int(s.replace(",", ""))  # noqa: E731
        out["traces"] = {"scanned": n(sel.group(1)), "rejected_by_maxctx": n(sel.group(2)),
                         "max_context_length": sel.group(3), "eligible": n(sel.group(4)), "loaded": n(sel.group(5))}
    valid = bool(recs) and out["p90_intvty"] is not None and out["tput_per_gpu"] is not None
    # The harness's own mark (InferenceX infx/bench/agentic/run.py:31): at most 10% of the measured requests failed.
    # Our earlier 1% rule was our own, wrongly credited to InferenceX (correction record, 2026-12-03).
    try:
        agg = json.loads((jsonl.parent / "profile_export_aiperf.json").read_text())
    except (OSError, ValueError):
        agg = {}
    ok_by_harness, why, n_ok, n_failed = _metrics().harness_valid(agg, len(recs), acc["errors"])
    out.update(requests_finished=n_ok, requests_failed=n_failed, harness_valid=ok_by_harness)
    if not ok_by_harness:
        valid = False
        out["invalid_reason"] = why
    if schedule is not None:
        out["arrival"] = arrival(jsonl, Path(schedule), arrival_tol, arrival_cut_s)
        if not out["arrival"]["ok"]:
            valid = False
            a = out["arrival"]
            out["invalid_reason"] = (f"the replay did not follow the trace's timestamps: {a.get('sent')} of "
                                     f"{a.get('scheduled')} first requests sent, KS {a.get('ks')} > {arrival_tol:g}")
    if mode == "fast" and duration_s < 900 and schedule is None:
        out["note"] = f"short smoke duration {duration_s} s (--unsafe-override); not a comparable fast-mode point"
    out["valid"] = valid
    return out
