"""Stage v3 end to end, through the real orchestrator in a dry run (no GPU, no Modal, no API): a v3 run reads a v1 run's
profile records (Inkling run 2's, arc/tests/fixtures/v3), drills into the site whose kind is not measured, predicts
before each job, proposes the levers the drill-down's numbers allow, the mock lanes change the engine, the orchestrator's
gate and the site's own gate (the change on, and off through its flag, arc/overhead_mocks.py) judge them, what passes
integrates, and the integrated engine's site is measured again and closed.

    bash logs/suite_slot.sh timeout 900 /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_overhead_loop_dry.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from arc.tests.test_launcher_dry import _create, _env, _stream, home  # noqa: F401  (the fixture)

FIX = Path(__file__).resolve().parent / "fixtures" / "v3"
OFF = {k: False for k in ("kernels", "sched", "specdec", "arith", "quant")}


def test_a_v3_run_drills_predicts_proposes_gates_on_the_site_and_integrates(home):  # noqa: F811
    v1 = home / "runs" / "inkling-v1-fixture" / "profile" / "A"
    v1.mkdir(parents=True)
    shutil.copy(FIX / "inkling_run2_D4.json", v1 / "D4.json")
    spec = {"model": "openai/gpt-oss-20b", "budget_usd": 800, "timeline_h": 168, "dry_run": True, "workload": {"conc": [1, 8]},
            "stage": "v3", "max_rounds": 3, "lanes": {**OFF, "step": True, "runtime": True},
            "overhead_loop": {"enabled": True, "profile_run": "inkling-v1-fixture", "min_lost_s_per_h": 10,
                              "profile_job": {"context": 1_048_576, "max_batch": 32, "setting": "release", "steps": 40}}}
    rid = _create(home, spec)
    p = subprocess.run([sys.executable, "-m", "arc.orchestrator", rid], cwd=home, env=_env(home), timeout=600,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    phases = _stream(home, rid, "phases")
    skipped = {r["phase"] for r in phases if r["kind"] == "phase_skipped"}
    assert skipped == {"plan", "hardware", "calibration", "profile", "winner", "release"}  # v1 ran the profile
    oloop = _stream(home, rid, "oloop")
    kinds = [r["kind"] for r in oloop]
    # the D4 idle matched no call in run 2: measured again (predictions first), then levers from what was measured
    assert kinds.index("drill_planned") < kinds.index("drill_result") < kinds.index("task")
    drill = next(r for r in oloop if r["kind"] == "drill_result")
    assert drill["scenario"] == "D4" and [x["verdict"] for x in drill["results"]] == ["inside", "inside", "inside"]
    jobs = home / "runs" / rid / "profile"
    assert sorted(x.name for x in (jobs / "oloop-drill-1").glob("*.json")) == ["D4@b19.json", "D4@b19p50000.json", "D4@b9.json"]
    tasks = [r["brief"] for r in oloop if r["kind"] == "task"]
    # the workload regime's decode at 8 users goes to the nearest measured shape (the drill's 9 users); the family's
    # scaling (measured on its full shape) makes L4 its first lever
    assert tasks[0]["lever"] == "L4" and tasks[0]["site"]["scenario"].split("@")[0] == "D4" and tasks[0]["site"]["kind"] == "H1"
    levers = {r["lever"]: r for r in _stream(home, rid, "levers") if r["kind"] == "lever_proposed"}
    ours = [k for k, v in levers.items() if v.get("source") == "overhead-loop"]
    assert ours and all(levers[k]["phase"] == "host gap" for k in ours)
    gates = [r for r in oloop if r["kind"] == "gate"]
    assert gates, kinds
    started = [r for r in oloop if r["kind"] == "gate_started"]
    assert all(s["params"]["variants"][0]["env"] == {g["flag"]: "0"} for s, g in zip(started, gates))
    states = {}
    for r in _stream(home, rid, "levers"):
        states.setdefault(r["lever"], {}).update(r)
    for g in gates:  # a lever that failed its site gate never merges; one that passed and merged closes its site
        if not g["pass"]:
            assert states[g["lever"]]["status"] == "failed" and "site's own gate" in states[g["lever"]]["evidence"]
    merged = [g for g in gates if g["pass"] and states[g["lever"]]["status"] == "merged"]
    assert merged, [(g["lever"][:40], g["pass"], states[g["lever"]]["status"]) for g in gates]
    again = [r for r in oloop if r["kind"] == "remeasure_result"]
    assert again and again[0]["scenario"] == "D4" and again[0]["verdict"] == "inside"
    closed = [r for r in oloop if r["kind"] == "gap_closed"]
    assert [(c["scenario"].split("@")[0], c["site_kind"]) for c in closed] == [("D4", "H1")]
    assert closed[0]["lost_now_ms"] < 0.5 * closed[0]["lost_before_ms"]
    print(json.dumps({"kinds": kinds, "gates": [(g["lever"][:50], g["pass"], g["why"]) for g in gates]}, indent=1))
