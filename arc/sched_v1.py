"""The scheduler's step table from stage v1's records (docs/inkling_sched.md): what one engine step costs, by kind.

    table = sched_v1.step_table(folder)       # folder: the profile phase's records (A/D*.json, B/P*.json, C/M1.json)
    sched_v1.decode_ms(table, users, context_tokens)
    sched_v1.prefill_ms(table, tokens, depth)

Three fits, each with the records it came from and how far each record is from it (a fit is a model; the residuals
say how good):
  decode   t0 + t1 x users + t2 x (context tokens summed over the users), least squares over the D scenarios
  prefill  f0 + tokens x (k0 + k1 x (depth + tokens / 2)), least squares over the P scenarios with one prompt: a chunk's
           attention reads the history before it plus half of itself, everything else grows with its tokens
  pool     the KV pool in tokens, from the record whose replica could not fit all its requests (D4: "the free cache
           (2545 parents) holds 19 of 32 requests of 102048 tokens (4103 parents needed)")
and the mixed scenario's fact: whether replies make progress while a prompt is read (M1's decode seconds and verify
rows over its window). Acceptance lengths in v1's records come from repeated text and are kept only as recorded.
"""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

import numpy as np

POOL_WHY = re.compile(r"free cache \((\d+) parents\) holds (\d+) of (\d+) requests of (\d+) tokens \((\d+) parents needed\)")


class V1Error(ValueError):
    pass


def _records(folder: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(Path(folder).glob("*/*.json")):
        if f.name == "job_result.json":
            continue
        d = json.loads(f.read_text())
        sc = d.get("scenario") or {}
        timed = [w for w in d.get("windows") or [] if w.get("step_ms")]  # a tool's own window (nsys, ncu) is not timed
        if sc.get("id") and timed and sc["id"] not in out:
            out[sc["id"]] = {**d, "windows": timed, "path": str(f)}
    if not out:
        raise V1Error(f"{folder}: no scenario records")
    return out


def _median(w: dict) -> float:
    return float(statistics.median(w["step_ms"]))


def _fit(rows: list[tuple[list[float], float]]) -> tuple[list[float], list[float]]:
    a = np.array([x for x, _ in rows], dtype=float)
    y = np.array([v for _, v in rows], dtype=float)
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    return [float(c) for c in coef], [float(v) for v in a @ coef]


def decode_rows(recs: dict) -> list[dict]:
    """Each decode scenario as (users that ran, context per user, median step ms)."""
    out = []
    for sid, d in recs.items():
        sc = d["scenario"]
        if sc.get("kind") != "decode":
            continue
        ran = int((d.get("batch_on_this_replica") or {}).get("ran") or sc["batch"])
        w = d["windows"][0]
        out.append({"id": sid, "users": ran, "context": int(sc["prompt_tokens"]), "step_ms": _median(w),
                    "acceptance_recorded": w.get("acceptance_length"), "path": d["path"]})
    return out


def prefill_rows(recs: dict) -> list[dict]:
    """Each one-prompt prefill window as (tokens, depth it starts at, step ms): depth = chunk x the chunks already read."""
    out = []
    for sid, d in recs.items():
        sc = d["scenario"]
        if sc.get("kind") != "prefill" or int(sc.get("batch") or 1) != 1:
            continue
        chunk = int(sc.get("chunk") or 0)
        for w in d["windows"]:
            tokens = min(chunk, int(sc["prompt_tokens"]))
            depth = chunk * int(w.get("step_index") or 0)
            out.append({"id": f"{sid}@{depth // 1000}k" if depth else sid, "tokens": tokens, "depth": depth,
                        "step_ms": _median(w), "path": d["path"]})
    return out


def pool_tokens(recs: dict) -> dict | None:
    """The KV pool in tokens, from a replica that could not fit its requests (free parents x tokens per parent)."""
    for sid, d in recs.items():
        m = POOL_WHY.search(str((d.get("batch_on_this_replica") or {}).get("why") or ""))
        if m:
            free, fit, asked, tokens, needed = (int(x) for x in m.groups())
            per_parent = asked * tokens / needed
            return {"tokens": round(free * per_parent), "parents": free, "tokens_per_parent": round(per_parent, 1),
                    "from": sid, "why": m.group(0)}
    return None


def mixed_fact(recs: dict) -> dict | None:
    """Whether replies progress while a prompt is read: the mixed scenario's decode seconds and verify rows."""
    d = recs.get("M1")
    if not d:
        return None
    w = d["windows"][0]
    c = w.get("counters") or {}
    decode_s = sum(float(v or 0) for k, v in c.items() if k.startswith("forward_execution_seconds:")
                   and k.split(":", 1)[1] in ("decode", "target_verify"))
    return {"steps": int(w.get("steps") or len(w["step_ms"])), "median_ms": _median(w), "wall_s": w.get("wall_s"),
            "prefill_s": float(c.get("forward_execution_seconds:prefill") or 0), "decode_s": decode_s,
            "verify_rows": float(c.get("spec_verify_rows") or 0), "replies": int(d["scenario"]["batch"]),
            "replies_progress": decode_s > 0 or float(c.get("spec_verify_rows") or 0) > 0, "path": d["path"]}


def step_table(folder: str | Path) -> dict:
    recs = _records(Path(folder))
    dec, pre = decode_rows(recs), prefill_rows(recs)
    if len(dec) < 3 or len(pre) < 3:
        raise V1Error(f"{folder}: {len(dec)} decode and {len(pre)} prefill windows; the fits need 3 of each")
    dcoef, dfit = _fit([([1.0, r["users"], r["users"] * r["context"]], r["step_ms"]) for r in dec])
    pcoef, pfit = _fit([([1.0, r["tokens"], r["tokens"] * (r["depth"] + r["tokens"] / 2)], r["step_ms"]) for r in pre])
    for r, f in zip(dec, dfit):
        r["fit_ms"], r["off_pct"] = round(f, 2), round(100 * (f / r["step_ms"] - 1), 1)
    for r, f in zip(pre, pfit):
        r["fit_ms"], r["off_pct"] = round(f, 2), round(100 * (f / r["step_ms"] - 1), 1)
    return {"folder": str(folder), "decode": {"t0_ms": dcoef[0], "t1_ms_per_user": dcoef[1], "t2_ms_per_token": dcoef[2],
                                              "rows": dec},
            "prefill": {"f0_ms": pcoef[0], "k0_ms_per_token": pcoef[1], "k1_ms_per_token_depth": pcoef[2], "rows": pre},
            "pool": pool_tokens(recs), "mixed": mixed_fact(recs)}


def decode_ms(table: dict, users: int, context_tokens: float) -> float:
    """One decode step of `users` replies holding `context_tokens` between them."""
    d = table["decode"]
    return max(0.0, d["t0_ms"] + d["t1_ms_per_user"] * users + d["t2_ms_per_token"] * context_tokens)


def prefill_ms(table: dict, tokens: float, depth: float) -> float:
    """One prompt-reading step of `tokens` starting at `depth` tokens of history."""
    p = table["prefill"]
    return max(0.0, p["f0_ms"] + tokens * (p["k0_ms_per_token"] + p["k1_ms_per_token_depth"] * (depth + tokens / 2)))
