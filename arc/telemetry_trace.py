"""Live traffic records (docs/telemetry_schema.md) -> the replay trace the product's load path already runs.

A deployed Resin server writes one `request` record per finished request. `to_trace` turns a window of them into
aiperf `mooncake_trace` rows, the format the `trace` workload feeds aiperf (infra/launcher/loadgen.py), so captured
traffic and an uploaded trace replay the same way:

* text-free (default): `input_length`, `output_length` and `hash_ids` (the record's salted `prefix_blocks`,
  renumbered), so the replay reproduces lengths and prefix sharing with synthetic text;
* with recorded content: a `payload` row holding the exact prompt token ids in the raw-token form the engine's
  `RawTokenRecipe` serves (infra/h200/arc_v41_proxy.py), so speculative-decoding acceptance and prefix hits replay on
  the real tokens.

Conversations replay closed-loop, as AgentX does: a session's first request in the window gets its arrival
`timestamp`; each later turn gets `delay`, the think time between its parent's finish and its own arrival.

A window cuts conversations that started before it, and the engine had their earlier context cached. With `warm_ms`
the trace first replays that context: one warm-up request per cut conversation at time 0 (the prefix the engine had
already seen, `reused_prefix_tokens` in whole blocks, one output token, session `warm-<session>`), and every real
request moves `warm_ms` later. Score only from `warm_ms` on.
"""
from __future__ import annotations

import json

# The raw-token prompt marker of infra/h200/arc_v41_proxy.RAW_PREFIX (a test keeps them equal).
RAW_PREFIX = "<<ARC_TOKEN_IDS>>"


def parent_of(records: list[dict]) -> dict[str, str | None]:
    """request_hash -> the request it continues (its parent's request_hash), as the engine linked them."""
    return {r["request_hash"]: r.get("parent_hash") for r in records}


def _ms(seconds: float) -> float:
    return round(seconds * 1000.0, 3)


BLOCK_TOKENS = 512  # tokens per `prefix_blocks` entry and aiperf's mooncake `hash_ids` block


def to_trace(records: list[dict], t0: float | None = None, *, content: dict[str, dict] | None = None,
             model: str = "", warm_ms: float = 0.0) -> list[dict]:
    """aiperf mooncake_trace rows for a window of request records, in arrival order.

    `t0` (unix s) is the window start, by default the first arrival. `content` maps request_hash -> content record;
    those requests become `payload` rows (`model` names the served model in them; output lengths are forced with
    `max_tokens` and `ignore_eos`, as the AgentX replay does). Records whose session started before the window keep
    their session: their first in-window turn is timed by `timestamp`; `warm_ms` > 0 adds their warm-up rows."""
    rows = sorted(records, key=lambda r: r["arrived_at"])
    if not rows:
        return []
    t0 = rows[0]["arrived_at"] if t0 is None else t0
    finished = {r["request_hash"]: r["arrived_at"] + r["e2e_s"] for r in rows}
    block_ids: dict[str, int] = {}
    last_turn: dict[str, str] = {}  # session -> its latest request in the window
    warm, out = [], []

    def prompt(row: dict, r: dict, tokens: int, output: int) -> dict:
        ids = (content or {}).get(r["request_hash"], {}).get("prompt_token_ids")
        if ids is not None:
            row["payload"] = {"model": model, "stream": True, "max_tokens": output, "ignore_eos": True,
                              "messages": [{"role": "user", "content": RAW_PREFIX + json.dumps(ids[:tokens])}]}
        else:
            blocks = r["prefix_blocks"][:-(-tokens // BLOCK_TOKENS)]
            row["input_length"] = tokens
            row["output_length"] = output
            row["hash_ids"] = [block_ids.setdefault(block, len(block_ids)) for block in blocks]
        return row

    for r in rows:
        session = r["session_hash"]
        previous = r.get("parent_hash") if r.get("parent_hash") in finished else last_turn.get(session)
        row: dict = {"session_id": session}
        if previous is None:
            row["timestamp"] = _ms(r["arrived_at"] - t0) + warm_ms
            seen = r["reused_prefix_tokens"] // BLOCK_TOKENS * BLOCK_TOKENS
            if warm_ms > 0 and r.get("parent_hash") and seen:
                warm.append(prompt({"session_id": f"warm-{session}", "timestamp": 0.0}, r, seen, 1))
        else:
            row["delay"] = max(0.0, _ms(r["arrived_at"] - finished[previous]))
        last_turn[session] = r["request_hash"]
        out.append(prompt(row, r, r["prompt_tokens"], r["output_tokens"]))
    return warm + out
