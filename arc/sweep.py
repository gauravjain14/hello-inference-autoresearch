"""The exhaustive sweep after every improvement (the owner's v4, "when a new benchmark or continuous traffic arrives,
the whole thing repeats recursively"; the lead, 2026-12-04 05:12): run by the app after each fixed-benchmark load, not
by anyone remembering.

When a named setting's gate has passed and the setting has a measured fixed-benchmark load, the app queues the rest of
the official sweep for it: every load of the fixed benchmark file (arc.fixed_benchmark.settings, 1..128 users, in the
file's order), and the reference engine's load wherever no valid reference record exists. Each queued load gets a
prediction on the run's ledger first (stream `predictions`), then its own runner (`python -m arc.fixed_bench_run`, one
per load, in its own systemd scope; its lease label lane-bench-fixed-* is launch class, arc.gpu_lease.class_of).
Nothing is queued twice: a load recorded (load_done, measured), started (load_start with no load_done after it), or
named by a live runner's command line counts as there. Stream `sweep`:
  sweep_planned  setting, the loads in order, for ours and the reference: queued / running / recorded, the predictions
  sweep_done     every planned load has its load_done: each load's numbers, ours against the reference's
`status(read)` is what the launch rule and the app's sweep chart read. ARC_SWEEP=off records the plan and starts
nothing (pytest's default).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from arc import fixed_benchmark as fb

LABEL = re.compile(r"^lane-bench-(?P<bench>[a-z]+)-(?P<model>.+?)-(?P<engine>resin|vllm)-(?:(?P<setting>.+?)-)?"
                   r"c(?P<conc>\d+)(?P<rest>-.*)?$")
NUMBERS = ("tput_per_gpu", "p50_ttft", "p90_ttft", "p90_intvty", "p50_intvty", "requests_finished")


def key_of(rec: dict) -> tuple | None:
    """(engine, setting or None, users) of a load_start or load_done record; None for a diagnostic load."""
    if rec.get("diagnostic") or rec.get("scored") is False or "-capture-" in str(rec.get("label") or ""):
        return None
    eng, conc = rec.get("engine"), rec.get("conc")
    setting = (rec.get("named_setting") or {}).get("name") if eng == "resin" else None
    if rec.get("kind") == "load_start":
        m = LABEL.match(str(rec.get("label") or ""))
        if not m:
            return None
        eng = m.group("engine")
        setting = m.group("setting") if eng == "resin" else None
        conc = int(m.group("conc"))
    if eng not in ("resin", "vllm") or conc is None:
        return None
    return (eng, setting if eng == "resin" else None, int(conc))


def loads_state(read, procs: list[tuple] | None = None) -> dict[tuple, dict]:
    """{(engine, setting, users): {status: recorded | running | failed, valid, t, point}} from the run's benchmark
    stream, with the loads live runners were started for (`procs`) counted as running."""
    out: dict[tuple, dict] = {}
    for r in read("benchmark"):
        k = key_of(r)
        if k is None:
            continue
        if r.get("kind") == "load_start":
            if (out.get(k) or {}).get("status") != "recorded":
                out[k] = {"status": "running", "t": r.get("t")}
        elif r.get("kind") == "load_done":
            pt = (r.get("points") or [{}])[0]
            if r.get("measured") == "measured":
                out[k] = {"status": "recorded", "valid": pt.get("valid") is not False, "t": r.get("t"),
                          "point": {n: pt.get(n) for n in NUMBERS}}
            elif (out.get(k) or {}).get("status") != "recorded":
                out[k] = {"status": "failed", "t": r.get("t"), "error": str(r.get("error"))[:200]}
    for k in procs or []:
        if (out.get(k) or {}).get("status") != "recorded":
            out[k] = {**(out.get(k) or {}), "status": "running", "by": "a live runner"}
    return out


def live_runners(rid: str) -> list[tuple]:
    """(engine, setting, users) of every arc.fixed_bench_run process of run `rid` on this machine, from its command
    line: a runner names all its loads at start, before it writes their load_start records one by one."""
    out = []
    for c in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            a = c.read_bytes().split(b"\0")
        except OSError:
            continue
        a = [x.decode(errors="replace") for x in a if x]
        if "arc.fixed_bench_run" not in a or rid not in a or "--quality" in a:
            continue
        opt = lambda f: a[a.index(f) + 1] if f in a and a.index(f) + 1 < len(a) else None  # noqa: E731
        eng = opt("--engine") or "vllm"
        if opt("--capture") not in (None, "off"):
            continue
        for x in (opt("--loads") or "").split(","):
            if x.strip().isdigit():
                out.append((eng, opt("--setting") if eng == "resin" else None, int(x)))
    return out


def predict(engine: str, conc: int, state: dict, setting: str | None) -> dict:
    """A load's prediction, written before it runs: ours scaled from our nearest measured load by the reference's
    own ratio between the two loads when both are recorded; otherwise the nearest measured load of the same engine and
    setting, unchanged; low confidence either way."""
    mine = {k[2]: v["point"] for k, v in state.items() if v.get("status") == "recorded" and v.get("valid")
            and k[0] == engine and k[1] == setting}
    ref = {k[2]: v["point"] for k, v in state.items() if v.get("status") == "recorded" and v.get("valid")
           and k[0] == "vllm"}
    if not mine:
        return {"how": "no measured load of this engine and setting to scale from: not predicted", "confidence": "none"}
    near = min(mine, key=lambda c: (abs(c - conc), c))
    base = mine[near]
    out = {"from_load": near, "confidence": "low"}
    if engine == "resin" and near in ref and conc in ref:
        for n in ("tput_per_gpu", "p90_intvty", "p90_ttft"):
            a, b, m = ref[near].get(n), ref[conc].get(n), base.get(n)
            if all(isinstance(x, (int, float)) and x for x in (a, b, m)):
                out[n] = round(m * b / a, 3)
        out["how"] = f"ours at {near} users times the reference's own ratio between {conc} and {near} users"
    else:
        for n in ("tput_per_gpu", "p90_intvty", "p90_ttft"):
            if isinstance(base.get(n), (int, float)):
                out[n] = base[n]
        out["how"] = f"the nearest measured load ({near} users) of the same engine and setting, unchanged"
    return out


def spawn_runner(rid: str, engine: str, setting: str | None, conc: int) -> dict:
    """One load's runner in its own systemd scope (a long-lived process: COMMON_BRIEF)."""
    code = Path(__file__).resolve().parents[1]
    argv = [sys.executable, "-m", "arc.fixed_bench_run", rid, "--engine", engine, "--loads", str(conc)]
    if setting:
        argv += ["--setting", setting]
    unit = f"arc-sweep-{engine}-{setting or 'ref'}-c{conc}"
    if subprocess.run(["which", "systemd-run"], capture_output=True).returncode == 0:
        argv = ["systemd-run", "--user", "--scope", "--collect", "--quiet", f"--unit={unit}"] + argv
    logd = code / "runs" / rid / "sweep"
    logd.mkdir(parents=True, exist_ok=True)
    log = open(logd / f"{engine}-{setting or 'ref'}-c{conc}.log", "ab")
    p = subprocess.Popen(argv, cwd=str(code), stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    return {"pid": p.pid, "unit": unit}


def after_load(rid: str, spec: dict, done: dict, record, read, spawn=None, procs: list[tuple] | None = None,
               loads: list[int] | None = None) -> dict:
    """After each scored fixed-benchmark load: close the sweeps whose loads all landed, then plan the sweep of this
    load's setting if its gate has passed and none is planned yet."""
    got = {"done": close(read, record)}
    if done.get("engine") != "resin" or done.get("measured") != "measured" or key_of(done) is None:
        return got
    ns = done.get("named_setting") or {}
    setting, gate = ns.get("name"), ns.get("gate")
    if not setting or gate != "passed":
        return {**got, "planned": None, "why": f"setting {setting!r}: gate {gate!r}, not passed"}
    if any(r.get("kind") == "sweep_planned" and r.get("setting") == setting for r in read("sweep")):
        return {**got, "planned": None, "why": f"the sweep of {setting} is already planned"}
    procs = live_runners(rid) if procs is None else procs
    st = loads_state(read, procs)
    allowed = fb.settings()["loads"]
    order = fb.order(loads or [c for c in fb.GOAL_LOADS if c in allowed])  # the goal's loads (no 32 or 64 users)
    plan: dict = {"ours": {}, "reference": {}}
    queue = []
    for c in order:
        o = st.get(("resin", setting, c)) or {}
        if o.get("status") == "recorded":
            plan["ours"][c] = "recorded"
        elif o.get("status") == "running":
            plan["ours"][c] = "running"
        else:
            plan["ours"][c] = "queued"
            queue.append(("resin", setting, c))
        f = st.get(("vllm", None, c)) or {}
        if f.get("status") == "recorded" and f.get("valid"):
            plan["reference"][c] = "recorded"
        elif f.get("status") == "running":
            plan["reference"][c] = "running"
        else:
            plan["reference"][c] = "queued" + (" (its record is not valid)" if f.get("status") == "recorded" else "")
            queue.append(("vllm", None, c))
    on = os.environ.get("ARC_SWEEP", "on").lower() not in ("off", "0", "no")
    spawn = spawn or spawn_runner
    started, preds = [], {}
    for eng, s, c in queue:
        pr = predict(eng, c, st, s)
        sha = record("predictions", {"kind": "prediction", "benchmark": "fixed", "before": "the load starts",
                                     "engine": eng, "setting": s, "conc": c, "source": "arc.sweep", **pr})
        preds[f"{eng}/{s or 'ref'}/{c}"] = sha if isinstance(sha, str) else None
        if on:
            started.append({"engine": eng, "setting": s, "conc": c, **spawn(rid, eng, s, c)})
    rec = {"kind": "sweep_planned", "setting": setting, "model": spec.get("model"), "gate": gate,
           "after_load": {"conc": done.get("conc"), "t": done.get("t")}, "loads": order,
           "ours": {str(k): v for k, v in plan["ours"].items()},
           "reference": {str(k): v for k, v in plan["reference"].items()},
           "queued": [{"engine": e, "setting": s, "conc": c} for e, s, c in queue], "predictions": preds,
           "started": started if on else "not started (ARC_SWEEP=off)", "class": "launch (lane-bench-fixed-* label)"}
    record("sweep", rec)
    return {**got, "planned": {k: rec[k] for k in ("setting", "ours", "reference")}, "started": len(started)}


def close(read, record) -> list[str]:
    """sweep_done for each planned sweep whose loads all have their load_done (measured or not)."""
    done_for = {r.get("setting") for r in read("sweep") if r.get("kind") == "sweep_done"}
    st = loads_state(read, [])
    out = []
    for r in read("sweep"):
        if r.get("kind") != "sweep_planned" or r.get("setting") in done_for:
            continue
        s = r["setting"]
        keys = [("resin", s, int(c)) for c in r.get("ours") or {}] + [("vllm", None, int(c)) for c in r.get("reference")
                                                                      or {}]
        if not all((st.get(k) or {}).get("status") in ("recorded", "failed") for k in keys):
            continue
        rows = []
        for c in r.get("loads") or []:
            o, f = st.get(("resin", s, c)) or {}, st.get(("vllm", None, c)) or {}
            rows.append({"conc": c, "ours": o.get("point") or o.get("status"), "reference": f.get("point")
                         or f.get("status"), "ours_valid": o.get("valid"), "reference_valid": f.get("valid")})
        record("sweep", {"kind": "sweep_done", "setting": s, "loads": rows,
                         "failed": [list(k) for k in keys if (st.get(k) or {}).get("status") == "failed"]})
        done_for.add(s)
        out.append(s)
    return out


def status(read) -> dict[str, dict]:
    """Per setting: planned (its sweep_planned), done (its sweep_done or None), and each load's state now, for ours and
    the reference: what the launch rule and the app's sweep chart read."""
    st = loads_state(read, [])
    out: dict[str, dict] = {}
    for r in read("sweep"):
        s = r.get("setting")
        if r.get("kind") == "sweep_planned":
            out.setdefault(s, {})["planned"] = r
        elif r.get("kind") == "sweep_done":
            out.setdefault(s, {})["done"] = r
    for s, v in out.items():
        loads = (v.get("planned") or {}).get("loads") or []
        v["loads"] = {c: {"ours": (st.get(("resin", s, c)) or {}).get("status", "not run"),
                          "reference": (st.get(("vllm", None, c)) or {}).get("status", "not run")} for c in loads}
        v.setdefault("done", None)
    return out
