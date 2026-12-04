"""A launcher run raised to lane priority (arc.lease_low.lane_priority_lease, the run's `priority_set` control
record): it posts a plain gpu_lease want the lanes can see, skips the queue of lane wants a low-priority run defers
to, and is held back only by an open lane_a-* want; arc.gpu_lease's new should_stop and hold leave its default
behaviour unchanged."""
from __future__ import annotations

import json
import os
import threading
import time

import pytest

from arc import gpu_lease, lease_low


@pytest.fixture()
def log(tmp_path, monkeypatch):
    lg = tmp_path / "gpu_leases.jsonl"
    op = tmp_path / "operator.json"
    op.write_text(json.dumps({"gpu_cap": 2}))
    monkeypatch.setattr(gpu_lease, "LOG", lg)
    monkeypatch.setattr(gpu_lease, "OPERATOR", op)
    monkeypatch.setattr(lease_low, "POLL_S", 0.2)
    return lg


def _line(lg, **kw):
    with open(lg, "a") as fh:
        fh.write(json.dumps({"pid": os.getpid(), "t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw}) + "\n")


def _records(lg):
    return [json.loads(x) for x in lg.read_text().splitlines() if x.strip()]


def test_a_promoted_run_posts_a_want_and_waits_its_turn_in_the_lane_class(log):
    """Since the GPU order (arc/gpu_lease.py: FIFO within a class), a promoted run is a lane-class want: it no longer
    skips a lane want that asked before it, and it goes before every run- or low-class want."""
    _line(log, op="acquire", id="a", gpus=2, label="lane-m-x")  # both GPUs held by a lane
    _line(log, op="want", id="w", gpus=1, label="lane-m-queued")  # a lane waits, earlier
    got = {}

    def run():
        with lease_low.low_priority_lease(1, "run-r1-reference", promoted=lambda: True):
            got["lease"] = True

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.6)
    wants = [r for r in _records(log) if r["op"] == "want" and r["label"] == "run-r1-reference"]
    assert len(wants) == 1 and wants[0]["priority"] == "lane"  # visible to the lanes' yield rules, as a lane
    _line(log, op="release", id="a")  # 2 free: the earlier lane want could use one, the promoted run the other
    t.join(10)
    assert got.get("lease") and any(r["op"] == "acquire" and r["label"] == "run-r1-reference" for r in _records(log))


def test_a_low_priority_run_posts_its_want_and_defers_to_a_lane(log, monkeypatch):
    """Every caller is in the queue now: a run-class want is posted at once and waits while a lane want could use the
    free GPU; a stop withdraws it."""
    monkeypatch.setattr(lease_low, "GRACE_S", 0.0)
    _line(log, op="want", id="w", gpus=1, label="lane-m-queued")
    _line(log, op="acquire", id="b", gpus=1, label="lane-k-y")
    stop = {"now": False}
    th = threading.Thread(target=lambda: pytest.raises(InterruptedError, lambda: lease_low.low_priority_lease(
        1, "run-r2-reference", should_stop=lambda: stop["now"]).__enter__()))
    th.start()
    time.sleep(0.8)
    stop["now"] = True
    th.join(10)
    mine = [r["op"] for r in _records(log) if r.get("label") == "run-r2-reference" or r.get("op") == "unwant"]
    assert mine == ["want", "unwant"]  # it waited in the queue and never took the GPU the lane could use


def test_lane_a_holds_a_promoted_run_back(log):
    _line(log, op="want", id="la", gpus=2, label="lane_a-gate-1")
    got = {}

    def run():
        with lease_low.lane_priority_lease(1, "run-r3-reference"):
            got["lease"] = time.time()

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.6)
    assert "lease" not in got  # GPUs are free, but lane_a waits: the standing rule
    assert any(r["op"] == "want" and r["label"] == "run-r3-reference" for r in _records(log))
    _line(log, op="unwant", id="la")
    t.join(10)
    assert "lease" in got


def test_a_stop_withdraws_the_want(log):
    _line(log, op="acquire", id="a", gpus=2, label="lane-m-x")
    with pytest.raises(InterruptedError):
        with gpu_lease.gpu_lease(1, "run-r4-reference", poll_s=0.1, should_stop=iter([False, False, True]).__next__):
            pass
    recs = [r for r in _records(log) if r.get("op") in ("want", "unwant")]
    assert [r["op"] for r in recs] == ["want", "unwant"] and recs[0]["id"] == recs[1]["id"]
    assert gpu_lease.wants() == []


def test_the_report_lists_every_operator_intervention():
    from arc.orchestrator import interventions
    ctl = [{"kind": "run_created", "t": "2026-12-02T15:23:10"},
           {"kind": "priority_set", "priority": "lane", "default": True, "t": "2026-12-02T15:23:10"},
           {"kind": "orchestrator_start", "t": "2026-12-02T15:23:10"},
           {"kind": "priority_set", "priority": "lane", "t": "2026-12-02T15:40:00", "summary": "the lead"},
           {"kind": "stop_requested", "t": "2026-12-02T15:46:00"},
           {"kind": "resume_requested", "t": "2026-12-02T15:47:00"}]
    assert interventions(ctl[:3]) == ["None: no operator action after launch."]  # the launch default is not one
    loose = interventions(ctl)
    assert len(loose) == 3 and all("no account recorded" in x for x in loose)  # nothing an operator did is hidden
    told = ctl + [{"kind": "operator_intervention", "records": [3, 4, 5], "summary": "GPU priority raised"}]
    out = interventions(told)
    assert out == ["1: GPU priority raised (ledger: control#3 priority_set at 2026-12-02T15:40:00, control#4 "
                   "stop_requested at 2026-12-02T15:46:00, control#5 resume_requested at 2026-12-02T15:47:00)"]


def test_a_resumed_run_shows_its_report_pending(monkeypatch):
    """A stop writes a report; after the resume it is not the run's report until the run ends again."""
    from arc import runs
    recs = {"control": [{"kind": "orchestrator_start", "t": "2026-12-02T15:23:10-0800"},
                        {"kind": "orchestrator_start", "t": "2026-12-02T15:39:56-0800"}],
            "phases": [{"kind": "phase_done", "phase": "plan", "t": "2026-12-02T15:23:10-0800", "summary": "p"},
                       {"kind": "phase_failed", "phase": "reference", "t": "2026-12-02T15:39:55-0800", "summary": "s"},
                       {"kind": "phase_done", "phase": "report", "t": "2026-12-02T15:39:55-0800", "summary": "stopped"},
                       {"kind": "phase_start", "phase": "reference", "t": "2026-12-02T15:39:56-0800"}]}
    monkeypatch.setattr(runs.ledger, "read", lambda rid, stream: recs.get(stream, []))
    ph = {p["name"]: p for p in runs._phases("r", alive=True)}
    assert ph["plan"]["state"] == "done" and ph["reference"]["state"] == "running"
    assert ph["report"]["state"] == "pending" and "before the resume" in ph["report"]["summary"]
    recs["phases"].append({"kind": "phase_done", "phase": "report", "t": "2026-12-02T19:00:00-0800", "summary": "done"})
    assert {p["name"]: p for p in runs._phases("r", alive=False)}["report"]["state"] == "done"


def test_the_reports_limits_come_from_the_runs_own_kar_records(monkeypatch):
    """A report never claims a capability the run did not use: the kar limit is derived from the kar stream, and the
    served markdown is rewritten from it whatever wording the orchestrator wrote (the lead, 2026-12-02)."""
    from arc import runs
    recs: dict[str, list] = {"kar": []}
    monkeypatch.setattr(runs.ledger, "read", lambda rid, stream: recs.get(stream, []))
    monkeypatch.setattr(runs, "_dry", lambda rid: False)
    assert runs.limits("r") == ["kar ran no kernel tasks in this run (no lane asked for it); all kernel work went "
                                "through the normal gate (op tests, fidelity, measurement)."]
    recs["kar"] = [{"kind": "kar_requested", "request": "k-1"},
                   {"kind": "kar_verdict", "request": "k-1", "status": "refused",
                    "log_tail": "kar is not installed on this launcher yet (lane K's launcher ...)"}]
    out = runs.limits("r")
    assert out == ["kar was not installed during this run; all kernel work went through the normal gate (op tests, "
                   "fidelity, measurement) (1 kar request refused)."]
    md = ("# Run r\n\n## Limits of this run\n\n- kar runs only tasks from its own read-only repository: ...\n\n"
          "Spend: $1.00 of $20\n")
    served = runs.report_markdown("r", md)
    assert "kar runs only tasks" not in served and "- kar was not installed during this run" in served
    assert served.endswith("\n\nSpend: $1.00 of $20\n") and served.startswith("# Run r\n\n## Limits of this run\n\n")
    recs["kar"] += [{"kind": "kar_requested", "request": "k-2"}, {"kind": "kar_task", "request": "k-2"},
                    {"kind": "kar_verdict", "request": "k-2", "status": "ok"}]
    assert runs.limits("r")[0].startswith("kar ran 1 kernel task, with the data-only layer")
    assert runs.report_markdown("r", None) is None
    # an older report keeps its text; what its records say about proof is added once. With no record there is nothing to
    # add (lane-g8's proof rule: test_what_is_proven_is_re_checked_with_the_registrys_rule)
    assert runs.report_markdown("r", "# no section\n") == "# no section\n"
    recs["capabilities"] = [{"kind": "capability_plan", "enabled": []}]
    old = runs.report_markdown("r", "# no section\n")
    assert old.startswith("# no section\n\n## Limits of the accuracy checks\n")
    assert old.count("The registry turned nothing on for this run") == 1


def test_the_ledger_hashes_integer_keys_as_they_read_back(tmp_path, monkeypatch):
    """A record with integer keys (kernel timings by size) verifies after the JSON round trip; a record written by the
    old hashing (integer keys sorted as numbers) is accepted only as such, and the report says so (lane U's find)."""
    import hashlib
    import json
    from arc import ledger
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    ledger.append("r", "kar", {"kind": "timing", "us": {48: 1.5, 64: 2.0, 96: 3.1, 128: 4.0}})
    assert ledger.verify("r") == {"kar": {"ok": True, "records": 1}}
    # the old way: hashed with the integer keys, then written
    rec = {"t": "2026-12-02T14:49:39-0800", "kind": "timing", "us": {4: 1.0, 16: 2.0}}
    prev = json.loads((tmp_path / "runs" / "r" / "ledger" / "kar.jsonl").read_text().splitlines()[-1])["sha"]
    old = hashlib.sha256((prev + json.dumps(rec, sort_keys=True, separators=(",", ":"))).encode()).hexdigest()
    with open(tmp_path / "runs" / "r" / "ledger" / "kar.jsonl", "a") as fh:
        fh.write(json.dumps({"rec": rec, "prev": prev, "sha": old}) + "\n")
    v = ledger.verify("r")["kar"]
    assert v["ok"] and v["numeric_keys"] == [2] and "numeric keys" in v["note"]
    ledger.append("r", "kar", {"kind": "next"})  # the chain goes on from it
    assert ledger.verify("r")["kar"]["ok"]
    lines = (tmp_path / "runs" / "r" / "ledger" / "kar.jsonl").read_text().splitlines()
    forged = json.loads(lines[1])
    forged["rec"]["us"]["16"] = 0.5  # a change after writing still breaks it
    lines[1] = json.dumps(forged)
    (tmp_path / "runs" / "r" / "ledger" / "kar.jsonl").write_text("\n".join(lines) + "\n")
    assert not ledger.verify("r")["kar"]["ok"]



def test_the_report_states_the_goal_per_load_only_as_far_as_the_points_show_it():
    from arc.orchestrator import _goal_label
    assert _goal_label(2.4, 1.1, 2.0) == "met"
    assert _goal_label(1.2, 0.9, 2.0) == "not met"
    assert "trades interactivity" in _goal_label(2.5, 0.8, 2.0)
    assert "ahead on both" in _goal_label(1.64, 1.64, 2.0)


def test_a_run_raised_to_launch_class_queues_with_the_launch_gates(log, tmp_path, monkeypatch):
    """The lead (2026-12-04): Inkling v2's kernel loop on the site that decides the launch queues in the launch class."""
    from arc import ledger, runs
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / "runs" / "r9").mkdir(parents=True)
    (tmp_path / "runs" / "r9" / "spec.json").write_text("{}")
    runs.set_priority("r9", "launch", "the lead: the kernel loop on the launch-deciding site")
    with pytest.raises(ValueError):
        runs.set_priority("r9", "urgent", "no such class")
    from arc.orchestrator import Orchestrator
    o = Orchestrator.__new__(Orchestrator)
    o.read = lambda stream: ledger.read("r9", stream)
    assert o.run_class() == "launch"
    got = {}
    with lease_low.low_priority_lease(1, "run-r9-kt-r0-remeasure2", promoted=lambda: False, priority=o.run_class()):
        got["lease"] = True
    want = [r for r in _records(log) if r["op"] in ("want", "acquire") and r["label"] == "run-r9-kt-r0-remeasure2"]
    assert got and want and want[0]["priority"] == "launch"


def test_a_launch_class_runs_agent_gpu_jobs_queue_at_launch_class_and_do_not_yield(log, tmp_path, monkeypatch):
    """The blind v2 run (1204-013634): its kernel probe, an agent GPU job (gpu_jobs.JobRun), posted its want at run
    class behind two 4-GPU run-class waiters although the run was set to launch class. A JobRun takes the class the
    orchestrator gives it, and a launch-class run's jobs never yield to lanes."""
    from arc import gpu_jobs, ledger, runs
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / "runs" / "r9").mkdir(parents=True)
    (tmp_path / "runs" / "r9" / "spec.json").write_text("{}")
    runs.set_priority("r9", "launch", "the lead: the kernel loop on the launch-deciding site")
    from arc.orchestrator import Orchestrator
    o = Orchestrator.__new__(Orchestrator)
    o.read = lambda stream: ledger.read("r9", stream)
    req = {"request": "j-kt-r0-probe0-probe", "agent": "kt-r0-probe0", "job": {"gpu": {"count": 1}}}
    run = gpu_jobs.JobRun(req, ["true"], tmp_path / "job", lease=True, label="run-r9-j-kt-r0-probe0-probe",
                          should_stop=lambda: False, should_yield=lambda: True, promoted=lambda: False,
                          priority=o.run_class())
    monkeypatch.setattr(run, "_drive", lambda: None)
    run.run()
    assert run.error is None
    want = [r for r in _records(log) if r["op"] == "want" and r["label"] == "run-r9-j-kt-r0-probe0-probe"]
    assert want and want[0]["priority"] == "launch"
    import inspect
    src = inspect.getsource(Orchestrator.start_job)  # the orchestrator hands its class to every agent job it starts
    assert "priority=self.run_class()" in src and 'self.run_class() != "launch"' in src


def test_a_launch_class_runs_own_job_yields_to_nothing_of_its_class():
    """Run 1204-013634's traced re-measure (the orchestrator's own job, launch class) yielded 23 s after it started to a
    launch-class fixed benchmark that had queued after it: the watcher asked should_yield() at the run class."""
    import inspect
    from arc.orchestrator import Orchestrator
    src = inspect.getsource(Orchestrator._run_local)
    assert 'should_yield(self.run_class() or "run")' in src
    assert lease_low.should_yield.__defaults__[0] == "run"  # callers without a class keep the run class


def test_an_operators_priority_reaches_the_run_wherever_it_lives_and_survives_restarts(tmp_path, monkeypatch):
    """Run 1204-013634: the lead set lane class from the main checkout while the run lives in another worktree; the record
    went to a new ledger of the same name in the main checkout and the run never read it (its next job queued at launch
    class). An operator's control record goes to the run's own home, a run nowhere is refused, and the class is read
    from the run's control stream at every lease, so it holds across stop, resume and reload."""
    from arc import ledger, runs, stages_app
    main, other = tmp_path / "main", tmp_path / "wt"
    (other / "runs" / "r9").mkdir(parents=True)
    (other / "runs" / "r9" / "spec.json").write_text("{}")
    (main / "runs").mkdir(parents=True)
    monkeypatch.setattr(ledger, "ROOT", main)
    monkeypatch.setattr(stages_app, "homes", lambda: [main, other])
    runs.set_priority("r9", "lane", "the lead: launch-path work first")
    assert not (main / "runs" / "r9").exists()  # no stray ledger
    assert [r["priority"] for r in ledger.read("r9", "control", root=other) if r["kind"] == "priority_set"] == ["lane"]
    with pytest.raises(ValueError, match="not in"):
        runs.set_priority("nowhere", "lane", "x")
    from arc.orchestrator import Orchestrator
    o = Orchestrator.__new__(Orchestrator)
    o.rid, o.rec = "r9", (lambda *a, **k: None)
    o.read = lambda stream: ledger.read("r9", stream, root=other)
    ledger.append("r9", "control", {"kind": "orchestrator_start", "pid": 1}, root=other)  # a resume or a reload
    assert o.run_class() is None and o.lane_priority()  # still lane after the restart
