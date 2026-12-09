"""The live system's timeline for the app's Live tab, from its own ledger (read only; nothing here writes).

The ledger stays where it was written (autoresearch-claude-live2/runs/live2-inkling-1203). Every event is one record of it.
A record that was declared void stays in the timeline, marked void with the reason on record. Live speed numbers are left
out of the texts: the run's own document says not to rely on them."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import os
from arc import ledger, spend

HOME = Path(os.environ.get("ARC_LIVE2_HOME") or (ledger.ROOT.parent / "autoresearch-claude-live2"))
LINE = "live2-inkling-1203"
DOC = ("lane-live2", "docs/live_loop.md")
# each event is told once: alerts and decisions that repeat a release record are left out here, and stay in the ledger
KEEP = {"releases": None, "control": None, "proposals": None, "alerts": ("drift", "alert_closed"), "live": ("canary_window", "rerun_done")}
SPEED = re.compile(r"p90 (?:interactivity|TTFT|first token) (?:[+-]?\d[\d.,]*%|x\d[\d.]*)(?: \(z [-\d.]+\))?")


def _rows(stream: str) -> list[dict]:
    f = HOME / "runs" / LINE / "ledger" / f"{stream}.jsonl"
    if not f.is_file():
        return []
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def chain_ok(stream: str) -> bool:
    prev = ledger.GENESIS
    for row in _rows(stream):
        if ledger.row_check(prev, row) is None:
            return False
        prev = row["sha"]
    return True


def plain(text: str) -> str:
    """A record's words without web addresses and live speed numbers."""
    t = re.sub(r"https?://\S+", "", str(text or ""))
    t = SPEED.sub("", t)
    t = re.sub(r"(?:,\s*)+(?=[;,.]|$)", "", t)
    t = re.sub(r"[:;,]\s*(?=[;,])|;\s*(?=;)", "", t)
    t = re.sub(r":\s*[;,]\s*", ": ", t)
    return re.sub(r"\s+", " ", t).strip(" ,;:")


def _window(r: dict) -> str:
    s = (r.get("split") or {}).get("sessions") or []
    verdict = "no worse" if r.get("no_worse") else "worse" if r.get("regression") else "not decided yet"
    got = (r.get("split") or {}).get("got")
    bits = [f"The judge looked at {r.get('version')}: {verdict}"]
    if len(s) == 2:
        bits.append(f"new sessions: {s[1]} on the canary, {s[0]} on the current engine" + (f" ({got:.0%} on the canary)" if isinstance(got, float) else ""))
    if r.get("regression"):
        bits.append(plain(str(r.get("why") or "")))
    return ". ".join(bits)


def _text(stream: str, r: dict) -> str:
    k = r.get("kind")
    if k == "canary_window":
        return _window(r)
    if k == "release_built":
        return f"Release {r.get('version')} built from engine {str(r.get('engine_commit'))[:7]}"
    if k == "release_stopped":
        return f"{r.get('version')}'s app was stopped"
    if k == "rollback_done" and r.get("to_version") == r.get("from_version"):
        return f"{r.get('to_version')} was brought back up: {re.sub(r'^bring the line back up ', '', plain(r.get('reason')))}"
    if k == "alert_closed":
        return f"The alert was closed: {plain(r.get('why') or r.get('reason'))}"
    if k == "rollback_done":
        return f"Back to {r.get('to_version')} from {r.get('from_version')}: {plain(r.get('reason'))}"
    if k == "deploy_failed":
        return f"The deploy of {r.get('version')} failed: {plain(str(r.get('reason')).splitlines()[0]).split(': .')[0][:120]}"
    if k == "deploy_ready":
        return f"{r.get('version')} is up and passed its start checks ({r.get('mode')} deploy)"
    if k == "rerun_done":
        # the gate's own numbers are of a replay, not of live traffic
        return f"Gate of {r.get('version')}: {'passed' if any(t.get('pass') for t in r.get('tried') or []) else 'not passed'}. {r.get('why') or ''}".strip()
    if k == "drift":
        return "Traffic drifted from what the engine was tuned for"
    if k == "kill_switch":
        return plain(r.get("summary"))
    return plain(r.get("summary") or r.get("reason") or r.get("why") or str(k).replace("_", " "))


def _voids(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    return [r for r in rows if r.get("kind") == "records_void"], [r for r in rows if r.get("kind") != "records_void"]


def _is_void(stream: str, r: dict, voids: list[dict]) -> dict | None:
    for v in voids:
        what = str(v.get("what") or "")
        m = re.search(r"the (\w+) record of (\d\d:\d\d:\d\d)", what)
        if m and r.get("kind") == m[1] and str(r.get("t"))[11:19] == m[2]:
            return v
        g = re.search(r"the gate behind release (rel-\w+)", what)
        if g and r.get("kind") == "release_built" and r.get("version") == g[1]:
            return {**v, "only": "the gate it came through is void"}
    return None


def _doc() -> tuple[str, str]:
    repo = ["git", "-C", str(Path(__file__).resolve().parent)]
    head = subprocess.run([*repo, "rev-parse", "--short", DOC[0]], capture_output=True, text=True)
    out = subprocess.run([*repo, "show", f"{DOC[0]}:{DOC[1]}"], capture_output=True, text=True)
    return head.stdout.strip(), out.stdout if out.returncode == 0 else ""


def limits() -> dict:
    """What the live lane wrote that readers must know, in its own words."""
    commit, text = _doc()
    part = lambda a, b: text[text.find(a): text.find(b, text.find(a))].strip() if a in text and b in text[text.find(a):] else ""  # noqa: E731
    know = part("What to know before relying on it:", "\n\n")
    means = part("**What a promotion means", "\n\n")
    bullets = [re.sub(r"\s+", " ", b).strip("- ").replace("**", "") for b in re.split(r"\n- ", know)[1:]]
    # the sentence that gives the live speed itself is left out: live speeds are not to be quoted
    bullets = [" ".join(x for x in re.split(r"(?<=\.) ", b) if "times as high" not in x) for b in bullets]
    return {"source": f"{DOC[1]} at {DOC[0]} {commit}" if commit else None, "bullets": bullets, "promotion": re.sub(r"\s+", " ", means).replace("**", ""),
            "sha256": hashlib.sha256((know + means).encode()).hexdigest() if know or means else None}


def live() -> dict:
    rows = {s: _rows(s) for s in KEEP}
    recs = {s: [r["rec"] for r in v] for s, v in rows.items()}
    voids = [r for r in recs["control"] if r.get("kind") == "records_void"]
    events = []
    for s, kinds in KEEP.items():
        for i, r in enumerate(recs[s]):
            if kinds is not None and r.get("kind") not in kinds:
                continue
            if r.get("kind") == "current" and r.get("version") == r.get("previous"):
                continue  # the rollback record at the same second says it
            v = _is_void(s, r, voids)
            events.append({"t": spend._ts(r.get("t")), "stream": s, "line": i + 1, "kind": r.get("kind"), "text": _text(s, r),
                           "void": bool(v), "void_why": (v or {}).get("only") or ("the record itself is void" if v else None)})
    events.sort(key=lambda e: (e["t"] or 0, e["stream"], e["line"]))
    done = [r for r in recs["releases"] if r.get("kind") == "canary_ended" and r.get("result") == "promoted"]
    last = done[-1] if done else None
    looks = [r for r in recs["live"] if r.get("kind") == "canary_window" and last and r.get("version") == last["version"] and r.get("no_worse") and
             (spend._ts(r["t"]) or 0) >= (spend._ts(last["t"]) or 0) - 900]
    got = [(r.get("split") or {}).get("got") for r in looks if isinstance((r.get("split") or {}).get("got"), float)]
    tries = sum(1 for r in recs["releases"] if r.get("kind") == "deploy_started" and last and r.get("version") == last["version"] and r.get("mode") == "canary")
    built = {r["version"]: str(r["engine_commit"])[:7] for r in recs["releases"] if r.get("kind") == "release_built"}
    return {"line": LINE, "events": events, "void": [{"t": spend._ts(r["t"]), "what": r.get("what"), "why": r.get("why"), "by": r.get("by")} for r in voids],
            "promoted": {"version": last["version"], "engine": built.get(last["version"]), "t": spend._ts(last["t"]), "why": plain(last.get("why"))} if last else None,
            "tries": tries, "split": round(sum(got) / len(got), 4) if got else None, "verdicts": len(looks),
            "last_record": max((e["t"] for e in events if e["t"]), default=None), "limits": limits(),
            "chain": {s: chain_ok(s) for s in KEEP}, "other_records": {"live": sum(1 for r in recs["live"] if r.get("kind") not in KEEP["live"])},
            "folder": str(HOME / "runs" / LINE / "ledger")}
