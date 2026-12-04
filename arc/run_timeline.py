"""A run's timeline in plain words, for the Run screen (GET /app/runs/{rid}/timeline): what happened and when, read from
the run's own ledger (phases, control, jobs, benchmark, decisions, alerts). Waiting spells collapse into one line with
their span, plumbing records (process starts, confirmations, lease hand-overs) are left out, and every line keeps its
stream and line number for Details. Also: the run's state as one sentence, the next thing it does, and the measurements
operators asked for, with where each stands (queued, running, done, withdrawn). Nothing here writes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from arc import stages_app

STREAMS = ("phases", "control", "jobs", "benchmark", "decisions", "alerts", "loop")

PHASE_WORDS = {"plan": "Plan", "feasibility": "Fit check", "hardware": "Hardware check", "weights": "Weights",
               "reference": "Quality reference", "calibration": "Reference on the official benchmark", "engine": "Our engine",
               "profile": "Profile", "accounting": "Time accounting", "winner": "Lever search", "loop": "Research loop",
               "release": "Release", "report": "Report"}

JOB_WORDS = {"resin": "Benchmark", "reference": "Quality reference", "profile": "Profile", "vllm": "vLLM benchmark",
             "kernel": "Kernel search", "gate": "Quality check"}

HEX = re.compile(r"(?:@sha256:\S*|\bpid \d+|\b[0-9a-f]{8,}\b)")
PATH = re.compile(r"(?:/home/\S+|runs/\S+|\S+\.jsonl?\b|\S+\.md\b)")


def _clean(s, n: int = 180) -> str:
    """A record's own words, without hashes or file paths, cut at a word boundary."""
    s = PATH.sub("", HEX.sub("", str(s or ""))).replace("()", "").replace("[]", "")
    s = re.sub(r"\s+([,;:.)])", r"\1", re.sub(r"\s{2,}", " ", s)).strip(" ;,")
    if len(s) <= n:
        return s
    cut = s[:n].rsplit(" ", 1)[0].rstrip(",;:")
    return cut + "…"


def _read(d: Path, stream: str) -> list[tuple[int, dict]]:
    f = d / "ledger" / f"{stream}.jsonl"
    out = []
    if f.exists():
        for i, ln in enumerate(f.read_text().splitlines(), 1):
            try:
                x = json.loads(ln)
            except ValueError:
                continue
            if isinstance(x, dict):
                out.append((i, x.get("rec", x)))
    return out


def _who(by) -> str | None:
    """'v2 lane (the lead, 2026-12-04)' -> 'the lead'; a plain name stays."""
    if not by:
        return None
    m = re.search(r"\((the [a-z]+)", str(by))
    return m.group(1) if m else str(by).split(" (")[0]


def _job_words(job: str | None, tag: str | None) -> str:
    tag = str(tag or "")
    if tag.startswith("op"):
        return f"{JOB_WORDS.get(job or '', (job or 'job').capitalize())} asked by an operator"
    m = re.search(r"c(\d+)$", tag)
    if job == "resin" and m:
        return f"Benchmark at {m.group(1)} user{'s' if m.group(1) != '1' else ''}"
    return JOB_WORDS.get(job or "", (job or "Job").capitalize())


def _prediction_words(p: dict | None) -> str | None:
    if not isinstance(p, dict) or p.get("predicted") is None:
        return None
    lo, hi = (p.get("band") or [None, None])[:2]
    unit = " ms" if str(p.get("metric", "")).endswith("_ms_p50") else ""
    band = f" (wrong if outside {lo:g}–{hi:g}{unit})" if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) else ""
    return f"prediction {p['predicted']:g}{unit} per step{band}"


def timeline(rid: str) -> dict:
    d = stages_app.run_dir(rid)
    if d is None:
        raise FileNotFoundError(rid)
    spec = {}
    try:
        spec = json.loads((d / "spec.json").read_text())
    except (OSError, ValueError):
        pass
    recs = sorted(((r.get("t") or "", s, i, r) for s in STREAMS for i, r in _read(d, s)), key=lambda x: (str(x[0]), x[1], x[2]))
    entries: list[dict] = []
    jobs: dict[str, dict] = {}
    skipped: list[str] = []
    wait: dict | None = None   # the open waiting spell: one line with its span

    def add(t, stream, line, title, detail=None, tag=None, kind=None, by=None, note=None):
        entries.append({"t": t, "title": title, "detail": detail or None, "tag": tag, "kind": kind, "by": by, "stream": stream, "line": line,
                        "note": _clean(note, 600) or None})
        return entries[-1]

    for t, s, i, r in recs:
        k, ph = r.get("kind"), r.get("phase")
        if s == "phases" and k == "phase_waiting" and not r.get("held") and re.match(r"waiting for \d+ GPU", str(r.get("summary") or "")):
            n = re.match(r"waiting for (\d+) GPU", r["summary"]).group(1)
            if wait and wait["phase"] == ph:
                wait["entry"]["until"] = t
                continue
            wait = {"phase": ph, "entry": add(t, s, i, f"Waiting for {n} GPU{'s' if n != '1' else ''}", "other work had the GPUs first", PHASE_WORDS.get(ph, ph), k)}
            continue
        if s == "phases" and k in ("phase_running",):
            continue
        wait = None if s == "phases" or s == "jobs" else wait
        if s == "phases":
            if k == "phase_skipped":
                skipped.append(PHASE_WORDS.get(ph, ph))
            elif k == "phase_start":
                if entries and entries[-1]["kind"] == "phase_start" and entries[-1]["tag"] == PHASE_WORDS.get(ph, ph):
                    continue
                add(t, s, i, f"{PHASE_WORDS.get(ph, ph)} started", None, PHASE_WORDS.get(ph, ph), k)
            elif k == "phase_done":
                summ = str(r.get("summary") or "")
                if ph == "reference":
                    v = re.search(r"vllm ([\d.]+)", summ, re.I)
                    g = re.search(r"gsm8k ([\d.]+)", summ, re.I)
                    detail = ", ".join(x for x in [f"vLLM {v.group(1)}" if v else None, f"GSM8K {100 * float(g.group(1)):.2f}" if g else None] if x) or _clean(summ)
                elif ph == "report":
                    res = r.get("result") or {}
                    gaps = res.get("open_gaps") or 0
                    n = len(gaps) if isinstance(gaps, (list, dict)) else int(gaps) if isinstance(gaps, (int, float)) else 0   # a list, or a count
                    detail = f"verdict: {res.get('verdict') or 'not recorded'}" + (f"; {n} open gap{'s' if n != 1 else ''}" if n else "")
                else:
                    detail = _clean(summ)
                add(t, s, i, f"{PHASE_WORDS.get(ph, ph)} done", detail, PHASE_WORDS.get(ph, ph), k)
            elif k == "phase_failed" and str(r.get("summary") or "").startswith("stopped"):
                continue   # the control stream's run_stopped says it
            elif k == "phase_failed":
                add(t, s, i, "Failed", _clean(str(r.get("summary") or "").replace("stopped: ", "")), PHASE_WORDS.get(ph, ph), k)
            elif k == "phase_waiting" and r.get("held"):
                m = re.match(r"held by (.+?) before (.+?): (.*)", str(r.get("summary") or ""))
                add(t, s, i, "Held", None, "operator act", k, _who(m.group(1)) if m else None, m.group(3) if m else r.get("summary"))
            elif k == "phase_waiting" and "not confirmed ended" in str(r.get("summary") or ""):
                continue   # a stopping job's confirmation: plumbing
            elif k == "phase_waiting":
                add(t, s, i, "Waiting", _clean(r.get("summary")), PHASE_WORDS.get(ph, ph), k)
        elif s == "control":
            by = _who(r.get("by"))
            if k == "run_created":
                add(t, s, i, "Started", _clean(str(r.get("summary") or "").replace("launched: ", "")), "launch", k)
            elif k == "resume_requested":
                m = re.match(r"resumed by (.+?\))", str(r.get("summary") or ""))
                add(t, s, i, "Resumed", None, "operator act", k, by or (_who(m.group(1)) if m else None), r.get("summary"))
            elif k == "stop_requested":
                add(t, s, i, "Stop asked", None, "operator act", k, by, r.get("summary"))
            elif k in ("run_stopped", "run_done", "run_failed", "run_refused"):
                add(t, s, i, {"run_stopped": "Stopped", "run_done": "Finished", "run_failed": "Failed", "run_refused": "Refused"}[k], _clean(r.get("summary")), None, k)
            elif k == "hold_requested":
                m = re.match(r"hold requested by (.+?): (.*)", str(r.get("summary") or ""))
                add(t, s, i, "Hold asked", None, "operator act", k, by or (_who(m.group(1)) if m else None), m.group(2) if m else r.get("summary"))
            elif k == "job_requested_operator":
                tag = r.get("tag")
                pw = _prediction_words(r.get("prediction"))
                about = re.sub(r"\s*\(operator job\)", "", str((r.get("params") or {}).get("about") or "")) or None
                jobs[tag] = {"tag": tag, "job": r.get("job"), "params": r.get("params"), "what": _clean(about or r.get("why"), 120), "why": _clean(r.get("why"), 400), "by": by,
                             "prediction": r.get("prediction"), "prediction_words": pw, "asked": t, "state": "queued"}
                add(t, s, i, f"Measurement added{f' by {by}' if by else ''}", "; ".join(x for x in [_clean(about or r.get("why"), 140), pw] if x), "operator act", k, by)
            elif k == "job_cancelled_operator":
                if r.get("tag") in jobs:
                    jobs[r["tag"]]["state"] = "withdrawn"
                add(t, s, i, f"Measurement withdrawn{f' by {by}' if by else ''}", jobs[r["tag"]]["what"] if r.get("tag") in jobs else None, "operator act", k, by,
                    re.sub(r"^operator job \S+ withdrawn by [^:]+: ", "", str(r.get("summary") or r.get("why") or "")))
            elif k in ("operator_note", "operator_intervention"):
                add(t, s, i, "Note", None, "operator act", k, by, r.get("summary") or r.get("text"))
            elif k == "priority_set":
                add(t, s, i, "GPU priority changed", None, "operator act", k, by, r.get("summary"))
            elif k == "reload_requested":
                add(t, s, i, "Moved to newer code", None, "operator act", k)
        elif s == "jobs":
            tag = r.get("tag")
            # the phases say when work starts; a job line is an operator's measurement starting, or a GPU job's end with its time
            if k == "job_start" and tag in jobs:
                jobs[tag]["state"] = "running"
                add(t, s, i, "Measurement started", jobs[tag]["what"], "job", k)
            elif k == "job_done" and not r.get("never_started") and r.get("job") not in ("fetch", "servable"):
                if tag in jobs:
                    jobs[tag]["state"] = "done" if r.get("rc") == 0 else "failed"
                mins = r.get("minutes")
                add(t, s, i, f"{_job_words(r.get('job'), tag)} {'done' if r.get('rc') == 0 else 'failed'}", f"{mins:g} min on the GPUs" if isinstance(mins, (int, float)) else None, "job", k,
                    note=r.get("error"))
        elif s == "benchmark" and k == "v0_point":
            p = r.get("point") or {}
            ttft = p.get("p50_ttft")
            ttft_s = ttft / 1000 if isinstance(ttft, (int, float)) and ttft > 50 else ttft   # the harness reports ms
            parts = [f"{p['tput_per_gpu']:,.0f} tok/s per GPU" if isinstance(p.get("tput_per_gpu"), (int, float)) else None,
                     f"TTFT p50 {ttft_s:.2f} s" if isinstance(ttft_s, (int, float)) else None,
                     f"between tokens p50 {p['p50_itl_ms']:.1f} ms" if isinstance(p.get("p50_itl_ms"), (int, float)) else None]
            conc = r.get("conc") or p.get("conc")
            add(t, s, i, f"Baseline, {conc} user{'s' if conc != 1 else ''}{', no drafting' if r.get('draft_tokens') == 0 else ''}", " · ".join(x for x in parts if x) or "not measured", "measurement", k)
        elif s == "decisions" and k == "decision":
            add(t, s, i, "Decision", _clean(str(r.get("summary") or "").split(":")[0], 80), None, k, note=r.get("summary"))
        elif s == "alerts" and k == "job_alert":
            add(t, s, i, "Alert", _clean(r.get("title") or r.get("summary")), "alert", k)
        elif s == "alerts" and k == "job_alert_resolved":
            add(t, s, i, "Alert resolved", None, "alert", k)
    if skipped:
        first = next((t for t, s, i, r in recs if s == "phases" and r.get("kind") == "phase_skipped"), None)
        entries.append({"t": first, "title": "Not in this run", "detail": ", ".join(dict.fromkeys(skipped)), "tag": None, "kind": "phase_skipped", "by": None, "stream": "phases", "line": None, "note": None})
    entries.sort(key=lambda e: str(e["t"] or ""))
    # a phase's end and its GPU job's end are one line: the phase's result, then the job's time
    for e in [x for x in entries if x["kind"] == "phase_done"]:
        j = next((x for x in entries if x["kind"] == "job_done" and x["title"] == e["title"] and str(x["t"])[:16] == str(e["t"])[:16]), None)
        if j:
            e["detail"] = " \u00b7 ".join(x for x in (e["detail"], j["detail"]) if x)
            entries.remove(j)

    # the state now: the newest phase record says it
    ph_recs = [r for _, r in _read(d, "phases")]
    last = ph_recs[-1] if ph_recs else {}
    queued = [j for j in jobs.values() if j["state"] == "queued"]
    running = [j for j in jobs.values() if j["state"] == "running"]
    k, summ = last.get("kind"), str(last.get("summary") or "")
    why_now = None
    if last.get("held"):
        m = re.match(r"held by (.+?) before (.+?): (.*)", summ)
        who = _who(m.group(1)) if m else None
        state = f"Held{f' by {who}' if who else ''} before its next measurement." if (running or queued) else f"Held{f' by {who}' if who else ''}."
        why_now, held = (_clean(m.group(3), 600) if m else _clean(summ, 600)), True
    elif k == "phase_waiting" and re.match(r"waiting for \d+ GPU", summ):
        gw = re.match(r"waiting for (\d+) GPU", summ).group(1)
        state, held = f"Waiting for {gw} GPU{'s' if gw != '1' else ''}.", False
    elif k in ("phase_running", "phase_start"):
        state, held = f"Working on {PHASE_WORDS.get(last.get('phase'), last.get('phase') or 'the run').lower()}.", False
    elif k == "phase_failed":
        state, held = "Stopped.", False
    elif k == "phase_done" and last.get("phase") == "report":
        state, held = "Finished.", False
    else:
        state, held = (f"At {PHASE_WORDS.get(last.get('phase'), last.get('phase') or '').lower()}." if last else "Not started."), False
    nxt = (f"Next: {running[0]['what']}." if running else f"Next: {queued[0]['what']}" + (f" ({len(queued)} measurements queued)." if len(queued) > 1 else ".")) if (running or queued) else None
    created = next((r.get("t") for _, r in _read(d, "control") if r.get("kind") == "run_created"), None)
    # a run the app launched has its control stream from its creation; a results folder (points, quality) has nothing to steer
    return {"id": rid, "model": spec.get("model"), "hardware": spec.get("hardware"), "started": created, "steerable": created is not None, "state": state, "held": held, "why": why_now, "next": nxt,
            "entries": entries, "operator_jobs": list(jobs.values()),
            "sources": [{"label": s, "path": f"runs/{rid}/ledger/{s}.jsonl"} for s in STREAMS if (d / "ledger" / f"{s}.jsonl").exists()]}
