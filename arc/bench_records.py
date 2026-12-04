"""Benchmark result files as ledger records: what was measured, on which engine, and what the numbers do not show.

    python -m arc.bench_records                 # shows what would be appended
    python -m arc.bench_records --append        # appends what is not on record yet

Reads runs/bench-1203/*.json and appends to the ledgers of the runs they belong to. Every record names its file and the
file's sha256, so each number can be checked. Nothing is edited or removed: a file that changes adds a record, and a
wrong label in a file stays on record with a correction next to it (kind agentx_point_correction, as arc/app_api.py
applies them). Scores are counted from the graded answers, one by one."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from arc import ledger

INKLING = "inkling-2-mini-h200x1-1203"
DEEPSEEK = "dsv41-h200"
BENCH = "bench-1203"
# the engines these results name; a label whose engine/ folder is the same code as one of these is that engine
ENGINES = {INKLING: ("0638c97", "7ffb099", "4360786", "2612192"), DEEPSEEK: ("ec2156a", "29e7fa5", "0a1d6f6")}
# what an engine is, as its own commits say it
NOTES = {"7ffb099": ("Both fixes are off by default: the long-read loop needs RESIN_INKLING_FAR_LOOP=1, and decode turns and short prompts "
                     "first are scheduler settings. This engine is not released.", ("d7367a7", "1b40be2"))}
SPEED = re.compile(r"^speed-inkling-(ours|vllm)-c\d+-")


def _git(*a: str) -> str:
    p = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), *a], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else ""


def engine_tree(commit: str | None) -> str:
    return _git("rev-parse", f"{commit}:engine") if commit else ""


def engine_of(run: str, label: str | None) -> str | None:
    """The engine a label means: the first known engine with exactly the same engine/ code; the label itself when none
    has; None when the label is not a commit here."""
    tree = engine_tree(label)
    if not tree:
        return None
    return next((e for e in ENGINES[run] if engine_tree(e) == tree), (label or "")[:7])


def _load(root: Path) -> list[tuple[Path, str, dict]]:
    out = []
    for f in sorted((root / "runs" / BENCH).glob("*.json")):
        raw = f.read_bytes()
        try:
            d = json.loads(raw)
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append((f, hashlib.sha256(raw).hexdigest(), d))
    return out


def _src(f: Path, sha: str) -> dict:
    return {"file": f"runs/{BENCH}/{f.name}", "sha256": sha}


def _short(p: dict) -> str | None:
    """The mode to show when the harness itself says a point is not comparable with a fast one."""
    note = str(p.get("note") or "")
    return f"short ({p.get('duration_s')} s)" if "not a comparable" in note else None


def speed_records(root: Path) -> list[tuple[str, str, dict]]:
    """[(run, stream, record)]: each measured point, then its corrections; a start that crashed is a record too."""
    out: list[tuple[str, str, dict]] = []
    for f, sha, d in _load(root):
        m = SPEED.match(f.stem)
        if not m:
            continue
        ours, base = m[1] == "ours", {"tag": d.get("tag"), "app_id": d.get("app_id"), "measured_at": d.get("ended_at"),
                                      "source": _src(f, sha)}
        points = (d.get("result") or {}).get("points") or []
        if not points and not d.get("ended_at"):
            continue  # still running: nothing to say yet
        if not points:
            out.append((INKLING, "points", {**base, "kind": "agentx_failed", "engine": "resin" if ours else "vllm",
                                            "conc": (d.get("conc") or [None])[0], "commit": d.get("commit"),
                                            "reason": str(d.get("error") or "no point was measured")[:300]}))
        for p in points:
            rec = {**base, "kind": "agentx_point" if ours else "ref_point", "role": "ours" if ours else "reference",
                   "engine": "resin" if ours else (d["result"].get("engine") or "vllm"), "commit": d.get("commit") if ours else None,
                   **{k: p.get(k) for k in ("conc", "mode", "duration_s", "tput_per_gpu", "output_tput_per_gpu", "p90_intvty",
                                            "p50_intvty", "p90_ttft", "p50_ttft", "requests", "errors", "valid",
                                            "invalid_reason", "note", "warmup_records", "warmup_errors")},
                   "gpus": p.get("gpus"), "settings": d.get("overrides") or d.get("serve_args_extra")}
            out.append((INKLING, "points", rec))
            fix = {"kind": "agentx_point_correction", "tag": rec["tag"], "conc": rec["conc"], "source": rec["source"]}
            if _short(p):
                out.append((INKLING, "points", {**fix, "mode": _short(p), "why": f"the harness's own note: {p['note']}"}))
            if ours:
                e = engine_of(INKLING, d.get("commit"))
                if e and not str(d.get("commit")).startswith(e):
                    out.append((INKLING, "points", {**fix, "commit": e, "why": f"the label {d['commit']} is the commit of the "
                                f"test files; its engine/ code is exactly that of {e}"}))
    return out


def note_records() -> list[tuple[str, str, dict]]:
    return [(INKLING, "points", {"kind": "engine_note", "commit": c, "note": n, "evidence": [f"{e} {_git('log', '-1', '--format=%s', e)}" for e in ev]})
            for c, (n, ev) in NOTES.items() if engine_tree(c)]


def write_note(run: str, bench: str, text: str, *, engine_config: dict | None = None, measured_at: str | None = None,
               supersedes: list[str] | None = None, **fields) -> str:
    """Append one note to a run's quality ledger, in the shape the app's quality reader takes (arc/quality_app.scores:
    notes by bench, each with its `text`): `text` is required and is what the page shows; `measured_at` is an ISO time
    (default now); an engine's sizes go in `engine_config`, never in a time field; `supersedes` names the ledger shas of
    earlier notes this one replaces (the ledger is append-only: they stay). Returns the record's sha.

    2026-12-03 20:10: notes without text, with the sizes in measured_at, took the Inkling page down (500)."""
    import time
    if not isinstance(text, str) or not text.strip():
        raise ValueError("a quality note needs its text: it is what the page shows")
    if not isinstance(bench, str) or not bench:
        raise ValueError("a quality note needs the bench it is about")
    when = measured_at or time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if not isinstance(when, str) or not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", when):
        raise ValueError(f"measured_at must be an ISO time, not {when!r}")
    rec = {"kind": "benchmark_note", "bench": bench, "text": text.strip(), "measured_at": when, **fields}
    if engine_config is not None:
        rec["engine_config"] = dict(engine_config)
    if supersedes:
        rec["supersedes"] = list(supersedes)
    return ledger.append(run, "quality", rec)


def _session(d: dict) -> list[dict]:
    r = d.get("result") or {}
    s = (r.get("worker") or {}).get("session") if isinstance(r.get("worker"), dict) else None
    return [x for x in (s or r.get("session") or []) if isinstance(x, dict)]


def score_records(root: Path) -> list[tuple[str, str, dict]]:
    """[(run, stream, record)]: every graded benchmark, counted from its rows. The latest grading of a run counts; one
    that answered only part of its questions says so."""
    files = _load(root)
    runs = {d.get("tag"): d for _, _, d in files if d.get("tag")}
    best: dict[str, tuple[Path, str, dict, str | None]] = {}
    for f, sha, d in files:
        if not f.stem.startswith("graded-"):
            continue
        for key, v in d.items():
            if isinstance(v, dict) and isinstance(v.get("rows"), list) and v.get("n"):
                if key not in best or v["n"] >= best[key][2]["n"]:
                    best[key] = (f, sha, v, d.get("_app_id"))
    out = []
    for key, (f, sha, v, grader) in sorted(best.items()):
        tag, bench, _pass = key.split("|")
        d = runs.get(tag, {})
        run = DEEPSEEK if tag.startswith("dsv41") else INKLING
        ours = "-ours-" in tag
        label = (d.get("engine_commit") or d.get("commit")) if ours else None
        as_run = next((s for s in _session(d) if (s.get("as") or s.get("bench")) == bench), {})
        rows = v["rows"]
        right = sum(1 for r in rows if r[1] == 1)  # a row: question, right, how it ended, tokens, finished
        if isinstance(v.get("acc"), (int, float)) and right != round(v["acc"] * v["n"]):
            raise ValueError(f"{f.name} {key}: counted {right} right, but the file's own score means {v['acc'] * v['n']:.0f}")
        out.append((run, "quality", {
            "kind": "benchmark_score", "tag": tag, "bench": bench, "engine": "resin" if ours else (d.get("engine") or "vllm"),
            "commit": label, "engine_commit": engine_of(run, label) if ours else None, "right": right,
            "n": v["n"], "of": v["of"], "cut_off": v.get("cut_off"), "errors": v.get("errors"),
            "limit": as_run.get("max_tokens"), "env": d.get("env") or None, "app_id": d.get("app_id"), "grader_app": grader,
            "measured_at": d.get("ended_at"), "source": _src(f, sha)}))
        if as_run.get("stopped_at_the_clock") and as_run.get("unfinished"):
            out.append((run, "quality", {"kind": "benchmark_stopped", "tag": tag, "bench": bench, "unfinished": as_run["unfinished"],
                                         "source": {"file": f"runs/{BENCH}/{tag}.json", "sha256": next((s for p, s, _ in files if p.stem == tag), None)},
                                         "why": "the run's own file says it was stopped at a clock time with questions unfinished"}))
        cut = {r[3] for r in rows if r[2] == "length"}
        if not as_run.get("max_tokens") and len(cut) == 1:
            out.append((run, "quality", {"kind": "benchmark_limit", "tag": tag, "bench": bench, "limit": cut.pop(), "source": _src(f, sha),
                                         "why": "the run file does not say the answer limit; every answer that was cut off stopped here"}))
    return out


# what a run was for, when its decider says so after the result: the mark names who decided, and the score keeps its place
MARKS = ((INKLING, "trace-ours-1203-071638", "trace32k", "diagnostic", "the lead, 2026-12-03, after the result",
          "a run with both fixes off (the long-read loop, and turns with short prompts first), on an engine that is not released"),
         (INKLING, "trace-ours-1203-070018", "trace32k", "diagnostic", "the lead, 2026-12-03, after the result",
          "a diagnostic run with the long-read loop off, on an engine that is not released"),)
EXTERNAL = Path(__file__).resolve().parent / "external" / "deepseek_ultrafast_readme.json"


def mark_records() -> list[tuple[str, str, dict]]:
    return [(run, "quality", {"kind": "benchmark_mark", "tag": tag, "bench": bench, "mark": mark, "by": by, "why": why})
            for run, tag, bench, mark, by, why in MARKS]


def oneuser_records(root: Path) -> list[tuple[str, str, dict]]:
    """The one-user runs of our DeepSeek engine (artifacts/oneuser), and another project's own numbers for the same task."""
    out = []
    for f in sorted((root / "runs" / DEEPSEEK / "artifacts" / "oneuser").glob("*-oneuser.json")):
        raw = f.read_bytes()
        d = json.loads(raw)
        on, off = d.get("overlap_on") or {}, d.get("overlap_off") or {}
        runs = [t for t in on.get("tetris") or [] if t.get("decode_tok_s")]
        rec = {"kind": "oneuser_result", "tag": d.get("tag"), "commit": d.get("commit"), "engine_commit": engine_of(DEEPSEEK, d.get("commit")),
               "app_id": d.get("app_id"), "gpus": d.get("gpus"), "runs": len(runs), "source": {"file": str(f.relative_to(root)), "sha256": hashlib.sha256(raw).hexdigest()}}
        for k in ("decode_tok_s", "step_ms_gpu", "step_ms_wall", "tokens_per_step", "first_s"):
            v = sorted(t[k] for t in runs if isinstance(t.get(k), (int, float)))
            rec[k] = {"min": v[0], "median": (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2, "max": v[-1]} if v else None
        rec["tokens"] = runs[0].get("tokens") if runs else None
        rec["same_text"] = all(t.get("same_text_as_first") for t in runs) if runs else None
        rec["long"] = [{k: x.get(k) for k in ("prompt_tokens", "first_s", "tokens", "prompt_tok_s")} for x in on.get("long") or []]
        rec["overlap_off"] = None if not off else {"ok": off.get("ok"), "errors": off.get("errors")}
        out.append((DEEPSEEK, "oneuser", rec))
    if out and EXTERNAL.exists():
        raw = EXTERNAL.read_bytes()
        e = json.loads(raw)
        rows = {k.replace("*", "").strip().lower(): v.replace("*", "").strip() for k, v in ([c.strip() for c in ln.split("|")[1:3]] for ln in e["lines"] if ln.startswith("| **"))}
        out.append((DEEPSEEK, "oneuser", {"kind": "external_numbers", "tag": e["name"], "url": e["url"], "read_at": e["read_at"], "hardware": "4 x GB300 (TP4)",
                                          "rows": rows, "lines": e["lines"], "words": "their own number, not run by us, on 4x GB300",
                                          "source": {"file": f"{e['url']} ({e['file']})", "sha256": e["sha256"]}}))
    return out


# what the scorecard says changed after a first result: its own words, from the commit it was read at
SCORECARD = ("lane-bench", "docs/benchmark_scorecard.md")
CHANGED = {"rule": "## The pass rule changed during the work", "humaneval": "**HumanEval: the test changed after a first result**",
           "long": "- **Why the test changed:**"}


def changed_records() -> list[tuple[str, str, dict]]:
    commit = _git("rev-parse", "--short", SCORECARD[0])
    text = _git("show", f"{SCORECARD[0]}:{SCORECARD[1]}") if commit else ""
    out = []
    for what, start in CHANGED.items():
        i = text.find(start)
        if i < 0:
            continue
        part = text[i:]
        if what == "rule":
            part = part[: part.find("\n## ", 3)]
        elif what == "humaneval":
            part = part[: part.find("\n\n- Before the runs")] if "\n\n- Before the runs" in part else part[: part.find("\n\n")]
        else:  # the bullets under "Higher limit: a second test", up to the next bold paragraph
            part = part[: part.find("\n\n")]
        for run in (INKLING, DEEPSEEK) if what == "rule" else (INKLING,):
            out.append((run, "quality", {"kind": "benchmark_note", "bench": what, "text": part.strip(),
                                         "source": {"file": f"{SCORECARD[1]} at {SCORECARD[0]} {commit}", "sha256": hashlib.sha256(part.strip().encode()).hexdigest()}}))
    return out


def _has_bench(root: Path) -> bool:
    return any((root / "runs" / BENCH / f"{tag}.json").exists() for _, tag, *_ in MARKS)


def _key(r: dict) -> tuple:
    s = r.get("source") or {}
    return (r.get("kind"), r.get("tag"), r.get("bench"), r.get("conc"), r.get("mode") if "correction" in str(r.get("kind")) else None,
            r.get("commit") if "correction" in str(r.get("kind")) or r.get("note") and r.get("kind") == "engine_note" else None, s.get("sha256"))


def pending(root: Path) -> list[tuple[str, str, dict]]:
    """What is not on record yet."""
    out = []
    for run, stream, rec in speed_records(root) + score_records(root) + note_records() + changed_records() + oneuser_records(root) + (mark_records() if _has_bench(root) else []):
        have = {_key(r.get("rec", r)) for r in ledger.read(run, stream)} if (root / "runs" / run / "ledger").exists() else set()
        if _key(rec) not in have:
            out.append((run, stream, rec))
    return out


def append(root: Path) -> int:
    todo = pending(root)
    for run, stream, rec in todo:
        (root / "runs" / run / "ledger").mkdir(parents=True, exist_ok=True)
        ledger.append(run, stream, rec)
    return len(todo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    todo = pending(ledger.ROOT)
    for run, stream, r in todo:
        print(run, stream, r["kind"], r.get("tag"), r.get("bench") or f"c{r.get('conc')}", r.get("engine_commit") or r.get("commit") or r.get("engine"),
              r.get("mode") or (f"{r.get('right')}/{r.get('n')}" if r.get("right") is not None else ""))
    print(f"{len(todo)} records to append" if not a.append else f"{append(ledger.ROOT)} records appended")


if __name__ == "__main__":
    main()
