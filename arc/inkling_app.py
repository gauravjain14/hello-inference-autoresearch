"""The Inkling-2-Mini run of 3 December in the app's run shape (arc/app_api.py serves it). Read only.

Everything comes from records: the benchmark points and scores of runs/inkling-2-mini-h200x1-1203 (arc/bench_records.py
appends them from the result files), and the live system's own ledger (the released engine)."""
from __future__ import annotations

import re
import time
from pathlib import Path

from arc import bench_records, ledger, quality_app, spend

RUN = bench_records.INKLING
MODEL = "thinkingmachines/Inkling-2-Mini"
# the labels of GPU jobs that work on Inkling (its benchmarks, speed tests and live system)
def lease_run(label: str, runs: list[str]) -> str | None:
    """The run a GPU lease belongs to, by its exact run id: an app job's lease is "run-<run id>-<job>". The longest
    known run id that the label carries whole wins, so "run-inkling-2-mini-h200x1-1203-140817-engine" belongs to the
    140817 run, not to inkling-2-mini-h200x1-1203. A lane's own label (lane-bench-..., lane-profile-...) names no run."""
    if not label.startswith("run-"):
        return None
    rest = label[4:]
    hits = [r for r in runs if rest == r or rest.startswith(r + "-")]
    return max(hits, key=len) if hits else None


def _known_runs() -> list[str]:
    from arc import stages_app
    return sorted({p.name for h in stages_app.homes() for p in (h / "runs").glob("*") if p.is_dir()})
LIVE = ledger.ROOT.parent / "autoresearch-claude-live2" / "runs" / "live2-inkling-1203" / "ledger"


def _ts(s) -> float | None:
    if isinstance(s, (int, float)):
        return float(s)
    if not isinstance(s, str) or not s:
        return None   # a record whose measured_at is not a time (a note's engine sizes, Dec 3 20:10): no time
    try:  # the result files' own times are this machine's local time
        return time.mktime(time.strptime(str(s), "%Y-%m-%d %H:%M:%S"))
    except ValueError:
        return spend._ts(s)


def _recs(stream: str) -> list[dict]:
    from arc.quality_app import live   # a record a later one supersedes is not read
    return live(RUN, stream)


def corrected(pts: list[dict]) -> list[dict]:
    """Points with every correction on record applied (kind agentx_point_correction); the stored ones are unchanged."""
    fix: dict[tuple, list[dict]] = {}
    for r in pts:
        if r.get("kind") == "agentx_point_correction":
            fix.setdefault((r.get("tag"), r.get("conc")), []).append(r)
    out = []
    for r in pts:
        mine = fix.get((r.get("tag"), r.get("conc")), []) if r.get("kind") in ("agentx_point", "ref_point") else []
        new = {k: c[k] for c in mine for k in ("mode", "commit") if c.get(k)}
        out.append({**r, **new, "corrected": "; ".join(str(c.get("why")) for c in mine),
                    "corrected_t": max(str(c.get("t") or "") for c in mine) or None} if mine else r)
    return out


def release() -> dict | None:
    """The release: the settings registry's entry named release whose gate passed (infra/launcher/inkling2_mini.json:
    its engine and its setting), with what the live system last promoted beside it (its own records) as `live`; the
    live system's promotion alone when the registry names none."""
    live = live_release()
    try:
        from arc import stages_app
        reg = [g for g in stages_app.settings_registry(RUN) if g["name"] == "release" and g["gate"] == "passed" and g.get("engine_commit")]
    except (OSError, ValueError, KeyError, TypeError):
        reg = []
    if not reg:
        return live
    g = reg[0]
    sup = [x for x in g.get("superseded") or [] if isinstance(x, dict)]
    return {"commit": g["engine_commit"][:8], "version": "setting release", "setting": "release", "t": None,
            "reason": "named by the settings registry: its gate passed on its own serving config", "source": g["source"],
            "superseded": [{"what": str(x.get("from") or "")[:160], "why": x.get("why"), "at": x.get("superseded_at")} for x in sup],
            "live": live}


def live_release() -> dict | None:
    """The engine the live system promoted, from its own records: {commit, version, t, reason}."""
    try:
        rows = [r for r in _live("releases")]
    except OSError:
        return None
    built = {r["version"]: r for r in rows if r.get("kind") == "release_built"}
    cur = next((r for r in reversed(rows) if r.get("kind") == "current"), None)
    b = built.get((cur or {}).get("version"))
    return {"commit": str(b["engine_commit"])[:7], "version": cur["version"], "t": spend._ts(cur.get("t")), "reason": cur.get("reason")} if cur and b else None


def _live(stream: str) -> list[dict]:
    import json
    f = LIVE / f"{stream}.jsonl"
    return [json.loads(x)["rec"] for x in f.read_text().splitlines() if x.strip()]


def _point(r: dict, role: str) -> dict:
    m = str(r.get("mode") or "")
    return {"conc": r.get("conc"), "p90_intvty": r.get("p90_intvty"), "tput_per_gpu": r.get("tput_per_gpu"), "p90_ttft": r.get("p90_ttft"),
            "engine": r.get("engine"), "mode": m, "mode_detail": m, "duration_s": r.get("duration_s"), "valid": r.get("valid"),
            "invalid_reason": r.get("invalid_reason"), "requests": r.get("requests"), "errors": r.get("errors"), "note": r.get("note"),
            "output_tput_per_gpu": r.get("output_tput_per_gpu"), "p50_intvty": r.get("p50_intvty"), "p50_ttft": r.get("p50_ttft"),
            "settings": ", ".join(f"{k}={v}" for k, v in r["settings"].items()) if isinstance(r.get("settings"), dict) else " ".join(map(str, r.get("settings") or [])) or None,
            "tag": r.get("tag"), "t": _ts(r.get("measured_at")), "sample": False, "role": role, "commit": r.get("commit"),
            "run_id": r.get("tag"), "app_id": r.get("app_id"), "source": (r.get("source") or {}).get("file"), "corrected": r.get("corrected")}


def _latest(pts: list[dict]) -> list[dict]:
    """One per run tag and load: a file that changed has more than one record, and the last one counts."""
    return sorted({(p["tag"], p["conc"]): p for p in pts}.values(), key=lambda p: (p["conc"], p["t"] or 0))


def _fixed() -> list[dict]:
    """The fixed benchmark's points of this model on this machine, from the fixed-benchmark runs (stages_app.fixed_points),
    in this page's point shape, each with its run, setting and record."""
    try:
        from arc import stages_app
        fx = stages_app.fixed_points(RUN)
    except (OSError, ValueError, KeyError, TypeError):
        return []
    try:   # the engine of a named setting's load: the registry entry whose source names that load's run
        reg = stages_app.settings_registry(RUN)
    except (OSError, ValueError, KeyError, TypeError):
        reg = []
    def engine_of(p: dict) -> str | None:
        hit = [g for g in reg if g["name"] == p.get("setting") and g.get("engine_commit") and str(p.get("run_id")) in str(g.get("from") or "")]
        return hit[0]["engine_commit"][:8] if hit else None
    return [{**p, "mode_detail": "official (the fixed benchmark, 3,600 s a load)", "sample": False, "corrected": None,
             "commit": p.get("commit") or engine_of(p), "commit_source": None if p.get("commit") else
             ("infra/launcher/inkling2_mini.json: the setting's entry names this load's run" if engine_of(p) else None)} for p in fx]


def pareto() -> dict:
    pts = corrected(_recs("points"))
    fx = _fixed()
    ours = _latest([_point(r, "ours") for r in pts if r.get("kind") == "agentx_point"] + [p for p in fx if p["role"] == "ours"])
    ref = _latest([_point(r, "reference") for r in pts if r.get("kind") == "ref_point"] + [p for p in fx if p["role"] == "reference"])
    rel = release()
    out = [p for p in ours if rel and (p["commit"] == rel["commit"] or (rel.get("setting") and p.get("setting") == rel["setting"]))]
    return {"axes": {"x": "p90_intvty (tok/s/user)", "y": "tput_per_gpu (tok/s/GPU)"},
            "reference": {"engine": "vllm", "points": ref},
            "ours": {"latest": out, "first": [], "history": ours},
            "candidates": [p for p in ours if p not in out], "goal": None}


def _spend(apps: set[str]) -> dict:
    """What the bill says for exactly the apps behind these results."""
    b = spend.billing(refresh=False)
    rows = [r for r in b.get("rows") or [] if r.get("object_id") in apps]
    usd = sum(float(r.get("cost") or 0) for r in rows)
    ends = [spend._ts(r.get("interval_start")) for r in b.get("rows") or []]
    return {"budget_usd": 0, "billed_usd": round(usd, 2), "estimated_usd": 0.0, "total_usd": round(usd, 2), "simulated": False,
            "billed_through": max(e for e in ends if e) + 3600 if any(ends) else None, "by_app": {}, "series": [],
            "rule": f"the Modal bill for the {len({r['object_id'] for r in rows})} apps behind the results on this page that are on the bill"
                    f" ({len(apps)} apps in the records); the work on the engine is not in it",
            "billing_age_s": round(time.time() - b["t"]) if b.get("t") else None, "billing_error": b.get("error")}


def summary() -> dict:
    p, q = pareto(), _recs("quality")
    failed = [r for r in _recs("points") if r.get("kind") == "agentx_failed"]
    times = [x["t"] for x in p["ours"]["history"] + p["reference"]["points"] if x["t"]] + [t for t in (_ts(r.get("measured_at")) for r in q) if t]
    apps = {a for r in _recs("points") + q for a in (r.get("app_id"), r.get("grader_app")) if a}
    ref_t = [x["t"] for x in p["reference"]["points"] if x["t"]]
    our_t = [x["t"] for x in p["ours"]["history"] if x["t"]]
    phases = [{"name": "calibration", "title": "Baseline", "state": "done" if ref_t else "pending", "started": None, "ended": max(ref_t, default=None),
               "summary": f"{len(ref_t)} measurements of vLLM"},
              {"name": "engine", "title": "Engine", "state": "done" if our_t else "pending", "started": None, "ended": max(our_t, default=None),
               "summary": f"{len(our_t)} measurements of our engine, {len(failed)} starts that crashed"}]
    hw = {"gpu": "H200", "count": 1}
    known = _known_runs()
    jobs = [v for v in spend.lease_rows("") if v["active"] and lease_run(v["label"], known) == RUN]  # its own jobs only
    doing = ", ".join(f"{v['label']} on {v['gpus']} GPU{'s' if v['gpus'] != 1 else ''}" for v in jobs) or None
    return {"api_version": "1.0", "source": "app_api", "id": RUN, "model": MODEL, "hardware": hw, "budget_usd": 0, "timeline_h": None,
            "dry_run": False, "workload": {"kind": "agentx", "mode": "short (600 s)", "conc": sorted({x["conc"] for x in p["ours"]["history"] + p["reference"]["points"]}),
                                           "duration_s": 600, "isl": None, "osl": None},
            "reference": "vllm", "created": min(times, default=None), "updated": max(times, default=None), "status": "running" if jobs else "idle", "activity": doing, "phase": "engine",
            "phases": phases, "spend": _spend(apps), "gpus": {"active": sum(v["gpus"] for v in jobs), "gpu_hours": None, "waiting": None}, "agents": None, "pid_alive": bool(jobs),
            "headline": None, "round": None, "stop": None, "links": {"self": f"/app/runs/{RUN}"}, "pareto": p, "extras": {"release": release()}}


def detail(ledger_state: dict) -> dict:
    s = summary()
    failed = [{"tag": r.get("tag"), "conc": r.get("conc"), "commit": r.get("commit"), "reason": r.get("reason"), "t": _ts(r.get("measured_at"))}
              for r in _recs("points") if r.get("kind") == "agentx_failed"]
    notes = [{"commit": r.get("commit"), "note": r.get("note"), "evidence": r.get("evidence")} for r in _recs("points") if r.get("kind") == "engine_note"]
    spec = {k: s[k] for k in ("model", "hardware", "budget_usd", "timeline_h", "workload", "reference", "dry_run")}
    return {**s, "spec": {**spec, "goal": None, "revision": None, "note": "Tonight's measured results, read from the result files"},
            "feasibility": None, "engine": None, "accounting": {"rows": [], "summary": None, "round": None}, "signals": None,
            "loop": {"rounds": [], "stop": None, "stop_rule": None}, "levers": [], "kernels": [], "gates": [], "agents_list": [], "decisions": [],
            "ledger": ledger_state, "extras": {**s["extras"], "crashed": failed, "engine_notes": notes, "operator": "lead",
                                               **_quality_fields()}}


def _quality_fields() -> dict:
    """The quality the page shows: by setting and config (quality_by_setting), and the table's rows from the same graded
    sessions, one per setting, config and benchmark (newest session each), so the table is never behind them; the run's
    own notes and pass rule stay. With no graded session, the run's own quality records as before."""
    q, groups = quality_app.scores(RUN), quality_by_setting()
    if not groups:
        return {"quality": q, "quality_by_setting": []}
    from datetime import datetime
    iso = lambda t: datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds") if t else None  # noqa: E731
    side = lambda x: x and {"right": x["right"], "n": x["n"], "of": x["n"], "tag": x["tag"], "file": x["file"],  # noqa: E731
                            "measured_at": iso(x.get("t")), "limit": None}
    # the run's own rows stay (their marks, stopped runs, second tests); each graded session they lack is added, labelled with its
    # setting and config, so no benchmark's newest row is older than its newest graded session
    have = {((r.get(k) or {}).get("tag"), r.get("bench")) for r in q.get("rows") or [] for k in ("ours", "ref")}   # a session holds several benchmarks
    rows = list(q.get("rows") or [])
    for g in groups:
        for x in g["sessions"]:
            o = x["ours"]
            bench = x["bench"].removesuffix("_http")
            if (o["tag"], bench) in have:
                continue
            have.add((o["tag"], bench))
            og = x.get("order_gate") or {}
            ses = og.get("sessions") or {}
            def paired(sd: str, fallback):   # an order-judged row shows its verdict's newest session, with every session it pairs
                xs = [s for s in ses.get(sd) or [] if s.get("t")]
                if not xs:
                    return side(fallback)
                n = max(xs, key=lambda s: s["t"])
                return {"right": n["right"], "n": o["n"], "of": o["n"], "tag": n["tag"], "file": n.get("graded"), "measured_at": iso(n["t"]),
                        "limit": None, "sessions": [s["tag"] for s in ses.get(sd) or []]}
            rows.append({"bench": x["bench"].removesuffix("_http"), "name": stages_name(x["bench"]),   # GSM8K over HTTP is GSM8K's questions "setting": g["setting"], "config": (g.get("config") or [None])[0],
                         "engine_commit": (str(o.get("commit"))[:8] if o.get("commit") else None), "env": None,
                         "ours": paired("ours", o), "ref": paired("ref", x.get("reference")),
                         "diff": og.get("mean_points") if og.get("mean_points") is not None else x.get("points"), "noise": None, "close": False,
                         "one_run": x.get("single_run"),   # the one-run comparison, kept as history beside the paired verdict
                         "result": ("score_only" if not (x.get("in_gate", True) and x.get("reference"))
                                    else x.get("result") or ("no_verdict" if x.get("order_gate") else None)), "mark": None, "second_of": None,
                         "order_gate": x.get("order_gate"),   # judged by paired question orders: its verdict, orders and bounds
                         "in_gate": x.get("in_gate", True), "about": x.get("about")})
    return {"quality": {**q, "rows": rows, "rows_from": "the run's quality records, and every graded session they lack (runs/bench-*/graded-*.json)"},
            "quality_by_setting": groups}


def stages_name(bench: str) -> str:
    from arc import stages_app
    return stages_app.QNAMES.get(bench, bench)


def quality_by_setting() -> list[dict]:
    """Every setting's quality against vLLM on the same questions, one group per setting and serving config, each with
    its sessions and files and its registry gate (the same rows the stage page's v4 shows: stages_app)."""
    try:
        from arc import stages_app
        v4 = next(s for s in stages_app.stages(RUN)["stages"] if s["id"] == "v4")
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return []
    return [{k: f.get(k) for k in ("title", "value", "note", "setting", "config", "registry_gate", "sessions", "source")}
            for f in v4.get("findings") or [] if f.get("sessions")]
