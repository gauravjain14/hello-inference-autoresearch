"""Benchmark scores for the Correctness tab: ours against vLLM on the same questions, under the owner's rule.

Counts come from the `quality` records (arc/bench_records.py); the result is worked out here from the counts and the
rule, so it can be checked by hand. A benchmark vLLM did not finish is a score only: neither a pass nor a fail."""
from __future__ import annotations

import json

from arc import ledger

LIMIT_POINTS = 1.0   # the owner's rule: at most one point below the reference on the same questions (the owner, 2026-12-04 01:54: 'let's loosen the error to -1%. -0.5% is too tight'; was 0.5 from Dec 3)
CLOSE_POINTS = 0.2   # a result this near the line is called a close call
RULES = [  # the owner's rule over time; a row whose result differs under an earlier line says so (`results_before`)
    {"points": 0.5, "from": "2026-12-03", "until": "2026-12-04T01:54-0800"},
    {"points": 1.0, "from": "2026-12-04T01:54-0800", "until": None, "said": "let's loosen the error to -1%. -0.5% is too tight"}]
NAMES = {"gsm8k": "GSM8K", "math500": "MATH-500", "humaneval": "HumanEval", "humaneval32k": "HumanEval", "mmlu_pro": "MMLU-Pro",
         "long": "Long prompts", "trace32k": "Long prompts, follow a variable", "long-8000": "Long prompts, 8,000 tokens", "long-32000": "Long prompts, 32,000 tokens"}
SECOND = {"humaneval32k": "humaneval", "trace32k": "long"}  # a test run again with another limit, and the first test it follows
ORDER = list(NAMES)


def live(run: str, stream: str) -> list[dict]:
    """A stream's records less those a later record supersedes (its "supersedes": the ledger shas of the records it
    replaces; the bench lane, Dec 3 20:15). Read from the file, where each line carries its sha."""
    f = ledger.ROOT / "runs" / run / "ledger" / f"{stream}.jsonl"
    if not f.exists():
        return []
    rows = []
    for ln in f.read_text().splitlines():
        try:
            x = json.loads(ln)
        except ValueError:
            continue
        rows.append((x.get("sha"), x.get("rec", x)))
    gone = {s for _, r in rows for s in (r.get("supersedes") or []) if isinstance(s, str)}
    return [r for sha, r in rows if not (sha and sha in gone)]


def _recs(run: str) -> list[dict]:
    return live(run, "quality")


def _answers(rec: dict) -> dict[str, int]:
    """Question -> right, from the graded file the record names; empty when the file is not what was recorded."""
    src = rec.get("source") or {}
    try:
        d = json.loads((ledger.ROOT / src["file"]).read_text())
        return {r[0]: int(r[1]) for r in d[f"{rec['tag']}|{rec['bench']}|1"]["rows"]}
    except (OSError, KeyError, ValueError, IndexError, TypeError):
        return {}


def noise_points(a: dict[str, int], b: dict[str, int]) -> float | None:
    """How far the difference could move by luck: 1.96 times its standard error, question by question, in points."""
    both = [a[q] - b[q] for q in a if q in b]
    if len(both) < 2 or len(both) != len(a):
        return None
    mean = sum(both) / len(both)
    var = sum((d - mean) ** 2 for d in both) / (len(both) - 1)
    return 196 * (var / len(both)) ** 0.5


def verdict(diff: float, limit: float = LIMIT_POINTS) -> tuple[str, bool]:
    """("pass" or "fail", whether it is within 0.2 points of the line)."""
    edge = diff + limit
    return ("pass" if edge >= -1e-9 else "fail"), abs(edge) < CLOSE_POINTS


def results_before(diff: float) -> list[dict]:
    """The result under each earlier line of the owner's rule where it differs from today's (kept as history)."""
    now = verdict(diff)[0]
    return [{"points": r["points"], "from": r["from"], "until": r["until"], "result": verdict(diff, r["points"])[0]}
            for r in RULES if r["until"] and verdict(diff, r["points"])[0] != now]


def scores(run: str) -> dict:
    recs = _recs(run)
    limits = {(r["tag"], r["bench"]): r["limit"] for r in recs if r.get("kind") == "benchmark_limit"}
    latest = {(r["tag"], r["bench"]): r for r in recs if r.get("kind") == "benchmark_score"}
    stopped = {(r["tag"], r["bench"]): r for r in recs if r.get("kind") == "benchmark_stopped"}
    marks = {(r["tag"], r["bench"]): {k: r.get(k) for k in ("mark", "by", "why")} for r in recs if r.get("kind") == "benchmark_mark"}
    side = lambda r: {k: r.get(k) for k in ("tag", "engine", "right", "n", "of", "cut_off", "errors", "measured_at")} | \
        {"limit": r.get("limit") or limits.get((r["tag"], r["bench"])), "file": (r.get("source") or {}).get("file")}  # noqa: E731
    refs = {r["bench"]: r for r in latest.values() if not r.get("engine_commit") and r["n"] == r["of"]}
    rows = []
    for r in latest.values():
        if not r.get("engine_commit"):
            if r["n"] != r["of"] and r["bench"] not in refs:  # vLLM started it and did not finish, and has no full score
                rows.append({"bench": r["bench"], "name": NAMES.get(r["bench"], r["bench"]), "engine_commit": None, "ours": None, "ref": side(r),
                             "result": "not_finished", "diff": None, "noise": None, "close": False, "second_of": SECOND.get(r["bench"]), "env": None})
            continue
        ref = refs.get(r["bench"])
        row = {"bench": r["bench"], "name": NAMES.get(r["bench"], r["bench"]), "engine_commit": r["engine_commit"], "ours": side(r),
               "ref": side(ref) if ref else None, "result": "score_only", "diff": None, "noise": None, "close": False,
               "second_of": SECOND.get(r["bench"]), "env": r.get("env"), "mark": marks.get((r["tag"], r["bench"])), "unfinished": None}
        cut = stopped.get((r["tag"], r["bench"]))
        if cut:  # it does not count either way: the questions it never finished could move it across the line
            row["result"], row["unfinished"] = "stopped", cut["unfinished"]
        elif r["n"] != r["of"]:
            row["result"] = "not_finished"
        elif ref and ref["of"] == r["of"]:
            row["diff"] = 100 * (r["right"] - ref["right"]) / r["n"]
            row["result"], row["close"] = verdict(row["diff"])
            if results_before(row["diff"]):
                row["results_before"] = results_before(row["diff"])
            row["noise"] = noise_points(_answers(r), _answers(ref))
        rows.append(row)
    rows.sort(key=lambda x: (ORDER.index(x["bench"]) if x["bench"] in ORDER else 99, (x["ours"] or x["ref"])["measured_at"] or ""))
    notes = {}
    for r in recs:   # a note in words; or (the bench lane, Dec 3 20:10) what a benchmark's sessions ran: engine, setting, sizes
        if r.get("kind") != "benchmark_note" or not r.get("bench"):
            continue
        text = r.get("text")
        if not text:
            sizes = r.get("measured_at") if isinstance(r.get("measured_at"), dict) else {}
            text = "; ".join(x for x in (
                f"engine {r['engine_commit']}" if r.get("engine_commit") else None,
                f"setting {r['setting']}" if r.get("setting") else "no named setting (the bench harness's own config)",
                ", ".join(f"{k} {v:,}" if isinstance(v, int) else f"{k} {v}" for k, v in sizes.items() if k != "source") or None,
                f"sessions {', '.join(r['sessions'])}" if isinstance(r.get("sessions"), list) else None) if x)
        src = r.get("source") if isinstance(r.get("source"), dict) else {}
        where = src.get("file") or (r["measured_at"].get("source") if isinstance(r.get("measured_at"), dict) else None)
        if r["bench"] in notes and not r.get("text"):
            notes[r["bench"]]["ran"] = text   # a written note stays; what the sessions ran is added to it
        else:
            notes[r["bench"]] = {"text": text, "source": where}
    return {"rows": rows, "notes": notes, "limit_points": LIMIT_POINTS, "close_points": CLOSE_POINTS, "rules": RULES}
