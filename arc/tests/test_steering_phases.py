"""In which phases do the owner's speed targets and Redirect change what a run does? (The app turns a control on only
where a test here shows it.) The real orchestrator in a scratch clone; no GPU, Modal or model API.

Today: the targets change the plan, and what the report prints of it; a job only through the layout saved when the
engine phase starts (the engine job runs it); no agent's brief. A redirect's text
reaches every agent started after it; its re-plan and fresh winner pass wait for the loop's next round.
"""
from __future__ import annotations

import ast
import json
import re
import subprocess

import pytest

from arc import ledger, steering
from arc.tests.test_launcher_dry import PY, REPO, _create, _env, _stream, home  # noqa: F401 (fixture)
from arc.tests.test_steering import RID, FakeOrch, ask, home as scratch  # noqa: F401 (fixture)
from arc.tests.test_steering_dry import _py, _steer, _until

SPEC = {"model": "openai/gpt-oss-20b", "budget_usd": 800, "timeline_h": 168, "dry_run": True, "workload": {"conc": [8]}}
TEXT = "chase decode; the prefill is fine"

TARGETS = """
import contextlib, json, re, sys
from pathlib import Path
from arc import agents, orchestrator, review, signing, steering
from arc.planner import api
api._deployable = lambda model, gpu: None  # every layout deployable: the two targets then pick different layouts
signing.key(create=True)
from arc import feasibility, mocks
feasibility._fetch = lambda model, revision: mocks.config_fixture(model)  # the bundled config: no network in tests
orchestrator.low_priority_lease = lambda *a, **k: contextlib.nullcontext()
agents.head = agents.alive = lambda *a: False
agents.outcome = lambda *a: {}
agents.worktree = lambda rid, name, *a, **k: (Path("/wt"), "b")
review.diff = lambda *a: ("+ x = 1", ["arc/x.py"])

def work(rid):
    o = orchestrator.Orchestrator(rid)
    o.anchor.load()
    res = o.plan_once()[0]  # this run's own plan and saved layout: a job that read either would differ
    o.rec("phases", "phase_done", phase="plan", result=res)
    o.rec("phases", "phase_start", phase="engine", **steering.engine_start_facts(rid, o.spec))
    plan, jobs, briefs, layouts = o.result("plan")["chosen"], {}, {}, {}

    def started(argv, d, t0, watch, **_):  # what a job gets: its command and its input file (the run's spec)
        params = json.loads((d / "params.json").read_text())
        for k in ("p90_intvty", "p90_ttft"):
            params["spec"]["slo"].pop(k)
        layouts[d.name] = params.pop("layout", None)
        jobs[d.name] = [argv, params]
        return 0
    o._run, o.dry, o.poll, o.check = started, False, 0, lambda *a, **k: None
    o.reused, o.resolve_reference, o.accepted_practical = (lambda *a: {}), (lambda: {}), (lambda: None)
    o.integration, o.candidate_base = (lambda: (Path("/wt"), "b")), (lambda req: "base")

    def start(rid, name, lane, brief, wt, **k):
        briefs[lane] = brief
        return {"agent": name, "lane": lane, "pid": 0}
    agents.start = start
    for call in (o.p_weights, o.p_reference, o.p_calibration, o.upgrade_reference,
                 lambda: o.engine_job(Path("/wt"), tag="engine", diagnostic=True)):
        with contextlib.suppress(RuntimeError):  # the job wrote no result
            call()
    for name in orchestrator.JOB_MIN:
        o.job(name, {}, f"direct-{name}")
    o.spec = steering.apply_overlay(o.spec, {"slo": {"p90_intvty": 61}})  # a target edit once the engine phase started
    o.rec("phases", "phase_done", phase="plan", result=o.plan_once()[0])
    with contextlib.suppress(RuntimeError):
        o.engine_job(Path("/wt"), tag="engine-after", diagnostic=True)
    after = {k: v for k, v in jobs["engine-after"][1].items() if k != "job_suffix"}
    after_same = layouts["engine-after"] == layouts["engine"] and after == {
        k: v for k, v in jobs["engine"][1].items() if k != "job_suffix"}
    o.mock_agents = True  # no sandbox or proxy is made for a brief
    for lane in steering.lanes():
        o.start_agent(f"{lane}-1", lane, Path("/wt"), "b", {"lever": "x", "phase": None, "regime": None})
    with contextlib.suppress(RuntimeError, OSError, KeyError):
        o._review({"request": "g", "commit": "c", "agent": "x-1", "lever": "x"})
    text = json.dumps([jobs, briefs], sort_keys=True).replace(rid, "RID")
    extra = {"layouts": layouts, "deployed": steering.deployed_plan(rid), "after_same": after_same}
    return plan, sorted(jobs), sorted(briefs), re.sub(r'"timeout_s": \\d+', "", text), extra

a, b = work(sys.argv[1]), work(sys.argv[2])
print(json.dumps({"plans": [a[0], b[0]], "jobs": a[1], "briefs": a[2], "lanes": sorted(steering.lanes()),
                  "same": a[1:4] == b[1:4], "extra": [a[4], b[4]]}))
"""


def test_the_targets_change_a_job_only_through_the_saved_layout(home):
    """In the jobs and briefs made here: the jobs of every phase's main call, every job name once with no input of its
    own, every lane's brief and the reviewer's. The next test searches the code for the rest. The engine job gets the
    layout saved when the engine phase started (the engine runs it); with that set aside, two runs whose targets pick
    different layouts make the same jobs and briefs, and a target edit after the engine phase started changes no job."""
    spec = {**SPEC, "hardware": {"gpu": "H200", "count": 4}}
    rids = [_create(home, {**spec, "note": "a"}), _create(home, {**spec, "note": "a", "slo": {"p90_intvty": 60}})]
    got = json.loads(_py(home, TARGETS, *rids).splitlines()[-1])
    assert got["plans"][0] != got["plans"][1]  # the planned layouts differ, so a job that read its own would too
    assert {"fetch", "reference", "reference-ab", "engine"} <= set(got["jobs"])
    # calibration: one job, or under the fixed benchmark (the standard mode, the default) one job per load
    assert "calibration" in got["jobs"] or any(j.startswith("calibration-fixed-vllm-c") for j in got["jobs"])
    assert set(got["briefs"]) == {*got["lanes"], "review"}
    assert got["same"]
    for plan, extra in zip(got["plans"], got["extra"]):
        assert extra["layouts"]["engine"] == extra["deployed"] and extra["deployed"]["chosen"] == plan
        assert all(v is None for k, v in extra["layouts"].items() if not k.startswith("engine"))
        assert extra["after_same"]


# Every file that may name the targets: the spec, the owner's edits, the API, the planner, the gate's check, and the live
# loop's re-run proposal (lane-l2), which plans the new traffic with them and runs no job.
MAY_NAME_THEM = {"arc/spec.py", "arc/steering.py", "arc/api_steering.py", "arc/api_v1.py", "arc/orchestrator.py",
                 "arc/slo.py", "arc/live/proposal.py", "arc/live/gate.py",  # gate: judges a live re-run, runs no job
                 "arc/audit.py",  # the app completeness audit: leaves SLO goals out of its evidence; runs no job
                 # the launch endpoint's own SLOs (availability, TTFT and ITL targets of live traffic), not a run's
                 # targets: computed from the gateway's meter and shown or alerted on; none runs a job
                 "arc/endpoint_ops.py", "arc/alerts.py", "arc/app_api.py", "arc/accounts.py",
                 *(f"arc/planner/{n}.py" for n in ("__init__", "api", "explain", "search", "validate", "workload"))}


def test_no_code_that_runs_a_job_reads_the_targets():
    """A job's input file holds the run's whole spec, the targets included. Searched here: all code in arc, infra and
    bench for the targets' name; the orchestrator may use it only to plan, to judge a gate's measurement
    (docs/workload_slo.md) and to report; and the code that runs jobs for the run's plan, which depends on the targets."""
    code = {str(f.relative_to(REPO)): f.read_text() for d in ("arc", "infra", "bench") for f in (REPO / d).rglob("*.py")
            if "tests" not in f.parts}
    assert {f for f, text in code.items() if re.search(r"\bslo\b", text, re.I)} == MAY_NAME_THEM
    tree = ast.parse(code["arc/orchestrator.py"])
    users = {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) for x in ast.walk(f)
             if "slo" in (getattr(x, "attr", None), getattr(x, "arg", None), getattr(x, "value", None))}
    assert users == {"compute_plan", "judge", "integrate", "_report_slo"}  # integrate: stores the verdict's slo block
    jobs = {f: text for f, text in code.items() if f.startswith(("infra/", "bench/")) or f == "arc/gpu_jobs.py"}
    assert len(jobs) > 10 and not [f for f, t in jobs.items() if re.search(r"plan\.json|deployed_plan|\bsteering\b", t)]


def test_the_targets_change_the_plan(home):
    rid = _create(home, {**SPEC, "hardware": {"gpu": "H100", "count": 1}})
    # every layout counts as deployable here: on one H100 the engine can deploy only TP1, whose point both targets meet
    got = json.loads(_py(home, "import json, sys\nfrom arc import steering\nfrom arc.orchestrator import Orchestrator\n"
                               "from arc.planner import api\napi._deployable = lambda model, gpu: None\n"
                               "o = Orchestrator(sys.argv[1])\na = o.plan_once()[0]\n"
                               "o.spec = steering.apply_overlay(o.spec, {'slo': {'p90_intvty': 60}})\n"
                               "b = o.plan_once()[0]\n"
                               "print(json.dumps([a['slo'], b['slo'], a['at_slo'] == b['at_slo']]))", rid))
    assert got[0] != got[1] and got[1]["p90_intvty"] == 60 and got[2] is False


@pytest.fixture(scope="module")
def redirected(home):
    """A dry run redirected before its first phase."""
    token = _py(home, "from arc import review; print(review.operator_secret(create=True).decode())")
    rid = _create(home, SPEC)
    _steer(home, rid, token, "redirect", text=TEXT, why="test")
    subprocess.run([PY, "-m", "arc.orchestrator", rid], cwd=home, env=_env(home), check=True, timeout=900)
    return token, rid


def test_a_redirects_text_is_in_every_later_agents_brief(home, redirected):
    _, rid = redirected
    agents = [r for r in _stream(home, rid, "agents") if r["kind"] == "agent_start"]
    lanes = {r["lane"] for r in agents}
    assert "winner" in lanes and len(lanes) > 2
    for r in agents:
        assert (TEXT in (home / r["brief"]).read_text()) == (r["lane"] != "review"), r["agent"]


def test_a_redirect_reaches_every_working_agent_at_its_next_lane_tool_call(scratch, monkeypatch, capsys):  # noqa: F811
    from arc import lane_tools
    tmp, token = scratch
    monkeypatch.setattr(lane_tools, "ROOT", tmp)
    o = FakeOrch()
    names = [a["agent"] for a in o.live]
    for a in o.live:
        ledger.append(RID, "agents", {"kind": "agent_start", **a})
        (tmp / "runs" / RID / "spool" / a["agent"]).mkdir(parents=True)
    for name in names:
        lane_tools.before(RID, name, "status")
    assert capsys.readouterr().err == ""  # nothing before the redirect
    ask(token, "redirect", text=TEXT, why="t")
    o.steer.apply_pending()
    n, = steering.nudges(RID)
    assert n["redirect"] and n["routed_to"] == names
    for name in names:
        lane_tools.before(RID, name, "status")
        err = capsys.readouterr().err
        assert "operator direction" in err and TEXT in err
        assert '"nudges": ["N1"]' in (tmp / "runs" / RID / "spool" / name / "requests.jsonl").read_text()
        lane_tools.before(RID, name, "status")
        assert capsys.readouterr().err == ""  # shown once


def test_a_redirects_re_plan_waits_for_the_loop(home, redirected):
    _, rid = redirected
    phases = _stream(home, rid, "phases")
    at = [i for i, r in enumerate(phases) if (r.get("result") or {}).get("replanned_by") == "redirect"]
    loop = next(i for i, r in enumerate(phases) if r["kind"] == "phase_start" and r["phase"] == "loop")
    assert len(at) == 1 and at[0] > loop  # sent before the plan phase, and not acted on until the loop


def _orchestrate(home, rid):
    log = open(home / "runs" / rid / "test-orchestrator.log", "ab")
    return subprocess.Popen([PY, "-m", "arc.orchestrator", rid], cwd=home, env=_env(home), stdout=log,
                            stderr=subprocess.STDOUT)


def _replans(home, rid):
    return [r for r in _stream(home, rid, "phases") if (r.get("result") or {}).get("replanned_by") == "redirect"]


def test_a_redirect_after_the_run_finished_changes_nothing_even_when_it_is_started_again(home, redirected):
    token, rid = redirected
    before = [len(_stream(home, rid, x)) for x in ("agents", "jobs", "levers")], len(_replans(home, rid))
    _steer(home, rid, token, "redirect", text="too late", why="test")
    assert _orchestrate(home, rid).wait(timeout=300) == 0
    assert ([len(_stream(home, rid, x)) for x in ("agents", "jobs", "levers")], len(_replans(home, rid))) == before
    assert not any("too late" in json.dumps(r) for r in _stream(home, rid, "steering"))


def test_a_redirect_to_a_run_the_owner_stopped_re_plans_when_it_is_started_again(home):
    token = _py(home, "from arc import review; print(review.operator_secret(create=True).decode())")
    rid = _create(home, SPEC)
    stop = "import sys; from arc import runs; runs.request_stop(sys.argv[1])"
    proc = _orchestrate(home, rid)
    try:
        _until("the loop", lambda: [r for r in _stream(home, rid, "phases") if r["kind"] == "phase_start"
                                    and r["phase"] == "loop"], proc=proc)
        _py(home, stop, rid)
        assert proc.wait(timeout=300) is not None
        assert not _replans(home, rid)
        _steer(home, rid, token, "redirect", text=TEXT, why="test")
        proc = _orchestrate(home, rid)
        _until("the re-plan", lambda: _replans(home, rid), proc=proc)
    finally:
        _py(home, stop, rid)
        proc.wait(timeout=300)
    assert len(_replans(home, rid)) == 1
