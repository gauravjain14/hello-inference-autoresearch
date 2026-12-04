"""What a measured AgentX load says about prompt reading and the prefix cache (docs/inkling_sched.md).

    python -m arc.sched_load <artifacts dir> [--table <v1 profile folder>] [--pool-tokens N]

From the harness's own per-request records (profile_export.jsonl) and the server's counters (aiperf's server-metrics export, JSON or CSV):
  hit rate       the server's cached prompt tokens / prompt tokens (arc.agentx_metrics.server_numbers)
  reads          each request's prompt reading, rebuilt in arrival order as one reader serves them (a request's read
                 starts when it arrives or when the one before it finished reading, and ends at its first token);
                 this is how a prefill-first engine reads, and an approximation for one that mixes steps
  kinds          a conversation's first turn reads its whole prompt ("first"); a later turn needs only what the last
                 turn did not have (its prompt minus the last prompt and reply: "new"); a later turn whose read took
                 longer than `reread_x` times what its new tokens need (by the v1 step table, or by the load's own
                 first-turn read rate) re-read a prompt the cache had lost ("reread")
  stalls         for each measured reply, the time its reply window overlaps other requests' reads, by their kind;
                 the share of that overlap spent on re-reads is the share of reply stalls that eviction caused
Everything is measured from the records except the split of a read into kinds, which uses the rule above.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from arc import agentx_metrics, sched_v1


def _find(d: Path, name: str) -> Path | None:
    hits = sorted(Path(d).rglob(name))
    return hits[0] if hits else None


def requests(export: Path) -> list[dict]:
    out = []
    for line in Path(export).read_text().splitlines():
        r = json.loads(line)
        m, x = r["metadata"], r.get("metrics") or {}
        val = (lambda k: (x.get(k) or {}).get("value"))
        if m.get("was_cancelled") or val("input_sequence_length") is None or val("time_to_first_token") is None:
            continue
        start = m["request_start_ns"] / 1e9
        out.append({"conv": m.get("conversation_id"), "turn": m.get("turn_index"), "isl": int(val("input_sequence_length")),
                    "osl": int(val("output_sequence_length") or 0), "start": start,
                    "first": start + val("time_to_first_token") / 1000, "end": m["request_end_ns"] / 1e9,
                    "warmup": m.get("benchmark_phase") == "warmup", "itl_ms": val("inter_token_latency")})
    return sorted(out, key=lambda r: r["start"])


def rebuild_reads(reqs: list[dict]) -> None:
    """Each request's read interval and its new tokens (in place)."""
    last: dict[str, dict] = {}
    busy_until = 0.0
    for r in reqs:
        prev = last.get(r["conv"])
        r["new_tokens"] = r["isl"] if prev is None else max(0, r["isl"] - prev["isl"] - prev["osl"])
        r["first_turn"] = prev is None
        last[r["conv"]] = r
        r["read_start"] = min(r["first"], max(r["start"], busy_until))
        r["read_s"] = r["first"] - r["read_start"]
        busy_until = max(busy_until, r["first"])


def read_seconds(table: dict | None, tokens: float, depth: float, rate: float | None) -> float:
    """What reading `tokens` after `depth` tokens of history takes: the v1 step table in 8,192-token chunks, else the
    load's own first-turn read rate (tokens per second)."""
    if table:
        s, done = 0.0, 0.0
        while done < tokens:
            n = min(8192.0, tokens - done)
            s += sched_v1.prefill_ms(table, n, depth + done) / 1000
            done += n
        return s
    return tokens / rate if rate else 0.0


def classify(reqs: list[dict], table: dict | None, reread_x: float = 3.0, floor_s: float = 1.0) -> dict:
    firsts = [r for r in reqs if r["first_turn"] and r["read_s"] > 0]
    rate = (sum(r["isl"] for r in firsts) / sum(r["read_s"] for r in firsts)) if firsts else None
    for r in reqs:
        if r["first_turn"]:
            r["kind"] = "first"
            continue
        need = read_seconds(table, r["new_tokens"], r["isl"] - r["new_tokens"], rate)
        r["kind"] = "reread" if r["read_s"] > max(floor_s, reread_x * need) else "new"
    return {"first_turn_read_rate_tok_s": rate and round(rate), "rule": f"reread: read > max({floor_s} s, {reread_x} x "
            f"what its new tokens need ({'v1 step table' if table else 'the load first turns read rate'}))"}


def stalls(reqs: list[dict]) -> dict:
    """Seconds measured replies overlapped other requests' reads, by the reads' kind."""
    by = {"reread": 0.0, "first": 0.0, "new": 0.0}
    reads = [r for r in reqs if r["read_s"] > 0]
    for r in reqs:
        if r["warmup"] or r["osl"] <= 1:
            continue
        lo, hi = r["first"], r["end"]
        for o in reads:
            if o is r or o["read_start"] >= hi or o["first"] <= lo:
                continue
            by[o["kind"]] += min(hi, o["first"]) - max(lo, o["read_start"])
    total = sum(by.values())
    return {"overlap_s": {k: round(v, 1) for k, v in by.items()},
            "share": {k: round(v / total, 3) for k, v in by.items()} if total else None}


def analyse(artifacts: str | Path, table: dict | None = None, pool_tokens: float | None = None) -> dict:
    d = Path(artifacts)
    export = _find(d, "profile_export.jsonl")
    if export is None:
        raise FileNotFoundError(f"{d}: no profile_export.jsonl")
    reqs = requests(export)
    rebuild_reads(reqs)
    rule = classify(reqs, table)
    meas = [r for r in reqs if not r["warmup"]]
    kinds = {k: sum(1 for r in meas if r["kind"] == k) for k in ("first", "new", "reread")}
    live = sorted(meas, key=lambda r: r["start"])
    server = agentx_metrics.server_numbers(export.parent)  # JSON or CSV export; "not measured" when neither is there
    rr = [r for r in meas if r["kind"] == "reread"]
    return {"artifacts": str(d), "requests": len(meas), "warmup_requests": len(reqs) - len(meas), "kinds": kinds,
            "reread_tokens": sum(r["isl"] for r in rr), "reread_read_s": round(sum(r["read_s"] for r in rr), 1),
            "prompt_tokens": sum(r["isl"] for r in meas), **rule,
            "cache_hit_rate_server": server.get("cache_hit_rate"), "server_metrics": server.get("server_metrics"),
            "pool_tokens": pool_tokens, "live_prompt_tokens_mean": _live_tokens(live),
            "stalls": stalls(reqs)}


def compare(ours: dict, ref: dict) -> dict:
    """Why one engine spends more time re-reading prompts than another, in two parts: how many tokens it re-read (the hit
    rate's part) and how long each took (the reading speed's part). With N re-read tokens and r seconds per token:
    ours - ref = (N_ours - N_ref) x r_ref + N_ours x (r_ours - r_ref)."""
    def rate(a):
        return a["reread_read_s"] / a["reread_tokens"] if a.get("reread_tokens") else None
    n_o, n_r, r_o, r_r = ours.get("reread_tokens") or 0, ref.get("reread_tokens") or 0, rate(ours), rate(ref)
    out = {"ours": {"reread_tokens": n_o, "reread_read_s": ours.get("reread_read_s"), "s_per_1k": r_o and round(1000 * r_o, 3),
                    "hit_rate": ours.get("cache_hit_rate_server")},
           "ref": {"reread_tokens": n_r, "reread_read_s": ref.get("reread_read_s"), "s_per_1k": r_r and round(1000 * r_r, 3),
                   "hit_rate": ref.get("cache_hit_rate_server")}}
    if r_o is None or r_r is None:
        out["split"] = "not measured: an engine re-read nothing"
        return out
    count, speed = (n_o - n_r) * r_r, n_o * (r_o - r_r)
    total = count + speed
    out["split"] = {"extra_reread_s": round(total, 1), "from_more_tokens_s": round(count, 1), "from_slower_reads_s": round(speed, 1),
                    "share_from_more_tokens": round(count / total, 3) if total else None,
                    "share_from_slower_reads": round(speed / total, 3) if total else None}
    return out


def _live_tokens(reqs: list[dict]) -> float | None:
    """The mean, over the window, of the prompt tokens held by every conversation's latest turn (what a cache that
    kept each live conversation whole would hold), sampled at each request start."""
    if not reqs:
        return None
    last_end: dict[str, float] = {}
    for r in reqs:
        last_end[r["conv"]] = max(last_end.get(r["conv"], 0.0), r["end"])
    held: dict[str, int] = {}
    samples = []
    for r in reqs:
        held[r["conv"]] = r["isl"] + r["osl"]
        samples.append(sum(v for c, v in held.items() if last_end[c] >= r["start"]))
    return round(sum(samples) / len(samples))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("artifacts")
    ap.add_argument("--table", help="stage v1's profile folder (arc/sched_v1.py)")
    ap.add_argument("--pool-tokens", type=float)
    ap.add_argument("--ref", help="the reference engine's artifacts dir: adds the split of the extra re-read time")
    a = ap.parse_args()
    table = sched_v1.step_table(a.table) if a.table else None
    out = analyse(a.artifacts, table, a.pool_tokens)
    if a.ref:
        ref = analyse(a.ref, None)
        out = {"ours": out, "ref": ref, "compare": compare(out, ref)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
