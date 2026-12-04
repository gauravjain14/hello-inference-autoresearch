"""A trace's conversations as the load tool replays them, and the check that it did.

aiperf's `mooncake_trace` treats each later row of a session as the *new part* of the conversation: it sends the earlier
turns and the engine's own replies again in front of it (its context mode DELTAS_WITHOUT_RESPONSES). A row captured from
an engine holds the *whole* prompt of its request. Sent as it is, every later prompt is far too long: on 2026-12-03 two
speed gates replayed 9,848 tokens a request on average where 3,913 were recorded.

    new_parts(rows, turns)   the rows to send: later turns of whole-prompt sessions cut to their new part
    check(export, rows)      None when every replayed prompt had the length its row says, else why not

`turns` says what a trace's later rows hold: "whole" (captured traffic), "new" (aiperf's own form), or "auto": whole when
a row's hash ids begin with every whole block of the turn before it, else new.
"""
from __future__ import annotations

import math

RULE = "turns-v2"  # how conversations are replayed; calibrations made under another rule are not reused (arc/reuse.py)
BLOCK = 512  # tokens per hash id (arc/trace_schema.py)
TOL_TOKENS, TOL_SHARE = 64, 0.02  # a replayed prompt may differ by the larger of the two (the lead, 2026-12-03)
LISTED = 5


def _len(row: dict, key: str) -> int | None:
    v = row.get(key)
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else None


def _continues(prev: dict, row: dict) -> bool:
    """Do this row's hash ids show that its prompt starts with the previous row's?"""
    a, b, n = prev.get("hash_ids"), row.get("hash_ids"), _len(prev, "input_length")
    whole = (n or 0) // BLOCK
    return (isinstance(a, list) and isinstance(b, list) and whole >= 1 and len(b) >= whole and b[:whole] == a[:whole]
            and (_len(row, "input_length") or 0) > (n or 0))


def new_parts(rows: list[dict], turns: str = "auto") -> tuple[list[dict], dict]:
    """(rows to send, what was done). A whole-prompt later row becomes its new part: its length minus the turn before
    and that turn's reply, with hash ids of its own (new text). A row with no new part (a conversation that was cut
    short) starts a session of its own, sent whole."""
    if turns not in ("auto", "whole", "new"):
        raise ValueError(f"turns must be auto, whole or new, not {turns!r}")
    ids = [h for r in rows for h in (r.get("hash_ids") or []) if isinstance(h, int) and not isinstance(h, bool)]
    next_id, timed = max(ids, default=0) + 1, any(r.get("timestamp") is not None for r in rows)
    last: dict = {}  # session -> its previous row, as recorded
    name: dict = {}  # session -> the name its current part is sent under
    start: dict = {}
    out, done = [], {"turns": turns, "rows": len(rows), "cut_to_new_part": 0, "started_anew": 0}
    for row in rows:
        sid = row.get("session_id")
        prev = last.get(sid) if sid is not None else None
        n, p = _len(row, "input_length"), _len(prev, "input_length") if prev else None
        if sid is not None:
            last[sid] = row
            start.setdefault(sid, row.get("timestamp") or 0)
        whole = prev is not None and n is not None and p is not None and (
            turns == "whole" or (turns == "auto" and _continues(prev, row)))
        if not whole:
            out.append({**row, "session_id": name[sid]} if sid in name else dict(row))
            continue
        d = n - p - (_len(prev, "output_length") or 0)
        sent = {k: v for k, v in row.items() if k != "hash_ids"}
        if d < 1:
            done["started_anew"] += 1
            name[sid] = f"{sid}#{done['started_anew']}"
            sent = {k: v for k, v in row.items() if k != "delay"}
            out.append({**sent, "session_id": name[sid], **({"timestamp": start[sid]} if timed else {})})
            continue
        k = math.ceil(d / BLOCK)
        sent.update(input_length=d, hash_ids=list(range(next_id, next_id + k)))
        next_id += k
        if sid in name:
            sent["session_id"] = name[sid]
        done["cut_to_new_part"] += 1
        out.append(sent)
    return out, done


def expected(sent: list[dict]) -> dict[str, list[int | None]]:
    """session -> the prompt tokens of each turn as aiperf sends it: every turn so far, plus the replies in between."""
    out: dict[str, list[int | None]] = {}
    total: dict[str, int | None] = {}
    for row in sent:
        sid = row.get("session_id")
        if sid is None:
            continue
        sid, n, o = str(sid), _len(row, "input_length"), _len(row, "output_length")
        before = total.get(sid, 0)
        now = None if before is None or n is None else before + n
        out.setdefault(sid, []).append(now)
        total[sid] = None if now is None or o is None else now + o
    return out


def check(export: list, sent: list[dict]) -> tuple[str | None, dict]:
    """(why the replay was not the trace or None, what was compared). export: aiperf's per-request lines. Every scored
    request is matched to its row by session and turn, and its prompt may differ by at most TOL_TOKENS or TOL_SHARE."""
    want = expected(sent)
    n = skipped = 0
    worst, off = 0.0, []
    by_turn: dict[int, list[float]] = {}
    for ln in export:
        md = ln.get("metadata") if isinstance(ln, dict) else None
        if not isinstance(md, dict) or md.get("benchmark_phase") != "profiling" or ln.get("error"):
            continue
        v = (ln.get("metrics") or {}).get("input_sequence_length")
        v = v.get("value") if isinstance(v, dict) else v
        turns, t = want.get(str(md.get("conversation_id"))), md.get("turn_index")
        e = turns[t] if turns and isinstance(t, int) and 0 <= t < len(turns) else None
        if not isinstance(v, (int, float)) or isinstance(v, bool) or e is None:
            skipped += 1
            continue
        n += 1
        worst = max(worst, abs(v - e))
        by_turn.setdefault(t, []).append(v - e)
        if abs(v - e) > max(TOL_TOKENS, TOL_SHARE * e):
            off.append((t, int(v), e))
    info = {"requests": n, "not_compared": skipped, "worst_tokens": worst, "off": len(off),
            "mean_difference_by_turn": {t: round(sum(x) / len(x), 1) for t, x in sorted(by_turn.items())}}
    if not want:
        return None, {**info, "note": "the trace names no session: its requests are single turns and can't be matched"}
    if not n:
        return "the replay could not be checked: no request could be matched to its row of the trace", info
    if off:
        show = "; ".join(f"turn {t + 1}: {v:,} tokens, {e:,} recorded" for t, v, e in off[:LISTED])
        return (f"the replay was not the recorded traffic: {len(off)} of {n} prompts differ by more than {TOL_TOKENS} "
                f"tokens and {TOL_SHARE:.0%} ({show})"), info
    return None, info
