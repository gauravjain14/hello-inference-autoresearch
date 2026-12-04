"""The schema check of a user's trace (mooncake-format JSONL), before any GPU time is spent on it.

The load harness replays the trace with aiperf's `mooncake_trace` loader (infra/launcher/loadgen.py). That loader's
row model (aiperf/dataset/loader/models.py, MooncakeTrace, harness tag agentx-v1.0.14) and its prompt builder
(aiperf/dataset/generator/prompt.py, _build_token_sequence) define what a row may hold; a row they would refuse fails
here instead, named by its line. Two checks go further than aiperf, because the replay would run but measure the
wrong thing:
- output_length is required: the harness sends ignore_eos, so a row without it decodes until the context is full.
- once any row has a timestamp, every session's first row needs one, and a session's timestamps never go back:
  a replay on the trace's own times (workload.arrival = "timestamps") fires each session at its first row's time.

The summary (rows, sessions, timing, token totals) is stored with the run's spec as workload.trace_stats.
"""
from __future__ import annotations

import json
import math

BLOCK_TOKENS = 512  # tokens per hash_id: aiperf's mooncake_trace default (--isl-block-size)
MAX_LISTED = 20  # problems listed in one error; the rest are counted
INPUTS = ("input_length", "text_input", "messages", "payload")
KNOWN = set(INPUTS) | {"output_length", "hash_ids", "timestamp", "delay", "session_id", "tools", "extra",
                       "assistant_responses", "type"}


class TraceError(ValueError):
    """The trace fails the schema; the message lists the problems by line."""


def _whole(v, lo: int) -> bool:
    return (not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and float(v).is_integer()
            and v >= lo)


def _time(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v >= 0


def _row_problems(r: dict, block: int) -> list[str]:
    out = []
    given = [k for k in INPUTS if r.get(k) is not None]
    if len(given) != 1:
        out.append(f"needs exactly one of {', '.join(INPUTS)} (has {', '.join(given) or 'none'})")
    n_in = r.get("input_length")
    if n_in is not None and not _whole(n_in, 1):
        out.append(f"input_length must be a whole number >= 1, got {n_in!r}")
    if r.get("text_input") is not None and not isinstance(r["text_input"], str):
        out.append("text_input must be a string")
    msgs = r.get("messages")
    if msgs is not None and not (isinstance(msgs, list) and msgs and all(isinstance(m, dict) and "role" in m
                                                                         for m in msgs)):
        out.append("messages must be a non-empty list of objects, each with a role")
    if r.get("payload") is not None and not (isinstance(r["payload"], dict) and r["payload"]):
        out.append("payload must be a non-empty object")
    n_out = r.get("output_length")
    if n_out is None:
        out.append("output_length is required (the replay ignores end-of-sequence, so it sets the reply's length)")
    elif not _whole(n_out, 1):
        out.append(f"output_length must be a whole number >= 1, got {n_out!r}")
    ids = r.get("hash_ids")
    if ids is not None:
        if n_in is None:
            out.append("hash_ids are only allowed with input_length")
        elif not (isinstance(ids, list) and all(_whole(h, 0) for h in ids)):
            out.append("hash_ids must be whole numbers >= 0")
        elif _whole(n_in, 1) and len(ids) > math.ceil(n_in / block):
            out.append(f"{len(ids)} hash_ids for {int(n_in)} tokens: at most {math.ceil(n_in / block)} "
                       f"(one per {block}-token block)")
    for k in ("timestamp", "delay"):
        if r.get(k) is not None and not _time(r[k]):
            out.append(f"{k} must be a finite number >= 0 (milliseconds), got {r[k]!r}")
    if r.get("session_id") is not None and not isinstance(r["session_id"], str):
        out.append(f"session_id must be a string, got {r['session_id']!r}")
    return out


def _peak_per_s(times_ms: list[float]) -> int:
    """The most arrivals inside any one-second window (infra/launcher/points.py counts a replay's the same way; arc.spec
    imports this module, so it stays free of the launcher's code, which lane sandboxes do not carry)."""
    t, best, i = sorted(times_ms), 0, 0
    for j in range(len(t)):
        while t[j] - t[i] >= 1000:
            i += 1
        best = max(best, j - i + 1)
    return best


def validate(text: str, block: int = BLOCK_TOKENS) -> dict:
    """Check every row of a mooncake-format JSONL trace; raise TraceError naming each bad line, else return the
    trace's summary."""
    problems: list[str] = []
    rows: list[tuple[int, dict]] = []
    for no, ln in enumerate(text.splitlines(), 1):
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except ValueError as e:
            problems.append(f"line {no}: not valid JSON ({e.msg})")
            continue
        if not isinstance(r, dict):
            problems.append(f"line {no}: not a JSON object")
            continue
        problems += [f"line {no}: {p}" for p in _row_problems(r, block)]
        rows.append((no, r))
    if not rows and not problems:
        raise TraceError("the trace has no rows")
    timed = any(r.get("timestamp") is not None for _, r in rows)
    seen: dict = {}  # session -> its last timestamp (None: none yet)
    sessions = 0
    for no, r in rows:
        sid = r.get("session_id") if isinstance(r.get("session_id"), str) else None
        ts = r.get("timestamp") if _time(r.get("timestamp")) else None
        first = sid is None or sid not in seen
        sessions += first
        if first and timed and ts is None:
            who = f"session {sid!r} starts" if sid is not None else "this row starts its own session (no session_id)"
            problems.append(f"line {no}: {who} without a timestamp, while other rows have one; a replay on the "
                            f"trace's times needs every session's first row timed")
        if sid is not None:
            last = seen.get(sid)
            if ts is not None and last is not None and ts < last:
                problems.append(f"line {no}: timestamp {r['timestamp']:g} is before the session's previous {last:g}")
            seen[sid] = ts if ts is not None else last
    if problems:
        n = len(problems)
        head = f"{n} problem{'s' if n > 1 else ''} in the trace"
        more = f"\n... and {n - MAX_LISTED} more" if n > MAX_LISTED else ""
        raise TraceError(head + ":\n" + "\n".join(problems[:MAX_LISTED]) + more)
    times = [float(r["timestamp"]) for _, r in rows if r.get("timestamp") is not None]
    span = (max(times) - min(times)) / 1000 if times else 0.0
    ins = [int(r["input_length"]) for _, r in rows if r.get("input_length") is not None]
    return {"rows": len(rows), "sessions": sessions, "timestamps": timed, "span_s": round(span, 3),
            "mean_rps": round(len(times) / span, 3) if span > 0 else None,
            "peak_rps": float(_peak_per_s(times)) if times else None,
            "input_tokens": sum(ins), "output_tokens": sum(int(r["output_length"]) for _, r in rows),
            "rows_without_token_count": len(rows) - len(ins), "max_input_tokens": max(ins) if ins else None,
            "max_request_tokens": max((int(r["input_length"]) + int(r["output_length"]) for _, r in rows
                                       if r.get("input_length") is not None), default=None),
            "unknown_keys": sorted({k for _, r in rows for k in r} - KNOWN)}
