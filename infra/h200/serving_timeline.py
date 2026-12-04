"""Serving-regime time accounting from a diagnostic AgentX run (CPU only).

  python -m infra.h200.serving_timeline <run dir with steps_rank*.jsonl [resin_requests.jsonl]>

Inputs (written by the ranks when the inference-observe tap is on):
  steps_rank<r>.jsonl     one line per BatchPlan at dispatch: t, phase, ids (engine sequence ids), q (query rows per
                          sequence), ctx/end for prefill plans (arc_observe.StepLog)
  resin_requests.jsonl    admit/finish lines per request (RESIN_REQUEST_LOG): engine request id, X-Request-Id,
                          queue_ms (HTTP enqueue -> engine admission), cached_tokens, ttft_ms (HTTP enqueue -> first token)

Reports: how prefill chunks interleave with decode steps under the 4-rank lockstep (share of wall time and of decode
steps that a chunk on any rank blocks), per-chunk prefill time against context, and the TTFT split into queueing
(render + admission), scheduler wait, prefill compute, with prefix-cache hits per request.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_steps(run_dir: str) -> dict[int, list[dict]]:
    out = {}
    for path in sorted(glob.glob(f"{run_dir}/steps_rank*.jsonl")):
        rank = int(Path(path).stem.removeprefix("steps_rank"))
        rows, pid = [], None
        for line in open(path):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("header"):
                pid = rec.get("pid")
                continue
            rec["pid"] = pid
            rows.append(rec)
        out[rank] = rows
    return out


def is_prefill(step: dict) -> bool:
    return "ctx" in step


def interleaving(steps: dict[int, list[dict]]) -> dict:
    """Steps are lockstep across ranks (EP collectives), so step i on every rank lasts until step i+1 starts."""
    n = min(len(v) for v in steps.values())
    if n < 2:
        return {"steps": n}
    ranks = sorted(steps)
    durations, any_prefill, decode_rows, prefill_tokens = [], [], [], []
    for i in range(n - 1):
        t0 = max(steps[r][i]["t"] for r in ranks)
        t1 = max(steps[r][i + 1]["t"] for r in ranks)
        durations.append(t1 - t0)
        pre = [sum(q for q, c, e in zip(steps[r][i]["q"], steps[r][i].get("ctx", []), steps[r][i].get("end", []))
                   if c < e) if is_prefill(steps[r][i]) else 0 for r in ranks]
        prefill_tokens.append(max(pre))
        any_prefill.append(max(pre) > 0)
        decode_rows.append(sum(len(steps[r][i]["ids"]) for r in ranks if not is_prefill(steps[r][i])))
    d = np.array(durations)
    p = np.array(any_prefill)
    rows = np.array(decode_rows)
    big = d < 60  # drop idle gaps between bursts (no work)
    out = {
        "steps": int(n), "wall_s": round(float(d[big].sum()), 1),
        "steps_with_prefill_on_any_rank": int(p.sum()),
        "share_of_wall_in_prefill_steps": round(float(d[big & p].sum() / max(d[big].sum(), 1e-9)), 3),
        "decode_step_ms_p50_without_prefill": round(float(np.median(d[big & ~p & (rows > 0)]) * 1e3), 2)
        if (big & ~p & (rows > 0)).any() else None,
        "step_ms_p50_with_prefill": round(float(np.median(d[big & p]) * 1e3), 1) if (big & p).any() else None,
        "decode_rows_waiting_during_prefill_steps": int(rows[p].sum()),
    }
    return out


def chunk_curve(steps: dict[int, list[dict]]) -> list[dict]:
    """Per prefill chunk on any rank: its context (start), tokens, and the lockstep step duration."""
    ranks = sorted(steps)
    n = min(len(v) for v in steps.values())
    out = []
    for i in range(n - 1):
        dur = max(steps[r][i + 1]["t"] for r in ranks) - max(steps[r][i]["t"] for r in ranks)
        for r in ranks:
            s = steps[r][i]
            if not is_prefill(s):
                continue
            for q, c, e in zip(s["q"], s["ctx"], s["end"]):
                if q > 1 and c < e:
                    out.append({"rank": r, "context": int(c), "tokens": int(q), "step_ms": round(dur * 1e3, 1)})
    return out


def curve_summary(chunks: list[dict], marks=(8192, 32768, 114688)) -> dict:
    out = {}
    for mark in marks:
        near = [c["step_ms"] for c in chunks if abs(c["context"] - mark) <= 4096 and c["tokens"] >= 1024]
        if near:
            out[f"~{mark // 1024}k"] = {"n": len(near), "step_ms_p50": float(np.median(near))}
    return out


def ttft_split(run_dir: str, steps: dict[int, list[dict]]) -> dict | None:
    path = Path(run_dir) / "resin_requests.jsonl"
    if not path.exists():
        return None
    admits, finishes = {}, {}
    for line in open(path):
        rec = json.loads(line)
        key = (rec.get("pid"), rec["request_id"])
        (admits if rec["event"] == "admit" else finishes)[key] = rec
    first_prefill, last_prefill = defaultdict(lambda: None), defaultdict(lambda: None)
    for rows in steps.values():
        for s in rows:
            if not is_prefill(s):
                continue
            for sid in s["ids"]:
                for key in ((s.get("pid"), sid), (None, sid)):  # (pid, id) when the session runs in the rank process
                    if first_prefill[key] is None:
                        first_prefill[key] = s["t"]
                    last_prefill[key] = s["t"]
    rows = []
    for key, a in admits.items():
        f = finishes.get(key)
        if f is None or f.get("ttft_ms") is None:
            continue
        ttft = f["ttft_ms"] / 1e3
        queue = a["queue_ms"] / 1e3
        sid = a["request_id"]
        start = first_prefill[(a.get("pid"), sid)] or first_prefill[(None, sid)]
        wait = max(0.0, start - a["t"]) if start else None
        rows.append({"ttft": ttft, "queue": queue, "sched_wait": wait,
                     "prefill": (ttft - queue - wait) if wait is not None else None,
                     "uncached": a["input_tokens"] - a["cached_tokens"], "hit": a["cached_tokens"] / a["input_tokens"]})
    if not rows:
        return {"requests": 0}
    t = np.array([r["ttft"] for r in rows])
    tail = [r for r in rows if r["ttft"] >= np.percentile(t, 90)]

    def mean(key, rs):
        v = [r[key] for r in rs if r[key] is not None]
        return round(float(np.mean(v)), 3) if v else None

    return {"requests": len(rows), "ttft_p50": round(float(np.median(t)), 3), "ttft_p90": round(float(np.percentile(t, 90)), 3),
            "mean_split_s": {k: mean(k, rows) for k in ("queue", "sched_wait", "prefill")},
            "p90_tail_split_s": {k: mean(k, tail) for k in ("queue", "sched_wait", "prefill")},
            "p90_tail_uncached_tokens_mean": mean("uncached", tail),
            "prefix_hit_token_share": round(float(sum(r["hit"] * 1 for r in rows) / len(rows)), 3),
            "cold_requests": sum(1 for r in rows if r["hit"] < 0.01)}


def main() -> None:
    run_dir = sys.argv[1]
    steps = load_steps(run_dir)
    report = {"interleaving": interleaving(steps) if steps else None}
    chunks = chunk_curve(steps) if steps else []
    report["prefill_chunks"] = curve_summary(chunks)
    report["ttft"] = ttft_split(run_dir, steps)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
