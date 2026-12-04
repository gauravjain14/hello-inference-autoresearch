"""The release phase in dry runs (docs/deploy.md): a finished run releases its gated engine, deploys it (simulated),
and rolls back by id from the command line, with every step in the ledger and the alerts. No GPU, Modal or API."""
from __future__ import annotations

import fcntl
import json
import subprocess

import pytest

from arc.spec import PHASES, RunSpec
from arc.tests.test_launcher_dry import PY, _env, _launch, _stream, _summary, home  # noqa: F401 (fixture)


def test_the_release_phase_runs_after_the_loop_and_its_settings_have_defaults():
    assert PHASES.index("release") == PHASES.index("loop") + 1 and PHASES[-1] == "report"
    r = RunSpec(model="openai/gpt-oss-20b").release
    assert r.deploy is False and r.canary_max_share == 0.5 and r.windows_k == 2 and r.ready_timeout_s >= 600
    with pytest.raises(ValueError):
        RunSpec(model="openai/gpt-oss-20b", release={"canary_max_share": 1.5})


@pytest.fixture(scope="module")
def done(home):  # noqa: F811
    return _launch(home, {"model": "openai/gpt-oss-20b", "budget_usd": 800, "timeline_h": 168, "dry_run": True,
                          "workload": {"conc": [1, 8]}, "release": {"deploy": True}})


def _cli(home, *args):  # noqa: F811
    return subprocess.run([PY, "-m", "arc.release", *args], cwd=home, env=_env(home), capture_output=True, text=True)


def test_a_finished_run_releases_its_last_gated_engine_and_deploys_it(home, done):  # noqa: F811
    d = _summary(home, done)
    assert all(p["state"] == "done" for p in d["phases"]) and d["loop"]["stop"]["verdict"] == "at_floor"
    rel = [r for r in _stream(home, done, "releases") if r["kind"] == "release_built"]
    assert len(rel) == 1 and rel[0]["deployable"] and rel[0]["version"].startswith("rel-")
    passed = [g for g in _stream(home, done, "gate") if g["kind"] == "gate_verdict" and g.get("lane") == "integration"
              and g.get("verdict") in ("confirmed", "neutral") and g.get("merged")]
    assert rel[0]["engine_commit"] == passed[-1]["commit"]
    assert {g["request"] for g in rel[0]["gates"]} >= {passed[-1]["request"]}
    v = rel[0]["version"]
    assert json.loads((home / "runs" / done / "releases" / v / "release.json").read_text())["version"] == v
    kinds = [r["kind"] for r in _stream(home, done, "releases")]
    assert kinds[kinds.index("deploy_started"):] [:3] == ["deploy_started", "deploy_ready", "current"]
    ready = next(r for r in _stream(home, done, "releases") if r["kind"] == "deploy_ready")
    assert ready["simulated"] and ready["mode"] == "full"
    alerts = [r for r in _stream(home, done, "alerts") if r["kind"] == "deploy"]
    assert alerts and alerts[-1]["alert_id"] == "deploy-1" and alerts[-1]["level"] == "info"
    report = (home / "runs" / done / "report.md").read_text()
    assert "## Release" in report and v in report and "end of sequence" in report


def test_rollback_by_id_from_the_command_line(home, done):  # noqa: F811
    v = next(r for r in _stream(home, done, "releases") if r["kind"] == "release_built")["version"]
    out = _cli(home, "rollback", done, "rel-000000000000", "--reason", "test")
    assert out.returncode == 2 and "no release rel-000000000000" in out.stderr
    out = _cli(home, "rollback", done, v, "--reason", "drill", "--by", "ci")
    assert out.returncode == 0, out.stderr
    rb = [r for r in _stream(home, done, "releases") if r["kind"] == "rollback_done"]
    assert rb[-1]["to_version"] == v and rb[-1]["by"] == "ci" and rb[-1]["reason"] == "drill"
    al = [r for r in _stream(home, done, "alerts") if r["kind"] in ("rollback", "rollback_serving")]
    assert [r["kind"] for r in al[-2:]] == ["rollback", "rollback_serving"]
    assert al[-1]["alert"] == al[-2]["alert_id"] and al[-1]["version"] == v and al[-2]["level"] == "critical"
    lst = json.loads(_cli(home, "list", done).stdout)
    assert lst["current"] == v and any(h["kind"] == "rollback_done" for h in lst["history"])
    # the command acted as the run's orchestrator: the ledger and its anchor still agree
    chk = subprocess.run([PY, "-c", "import sys; from arc.orchestrator import Orchestrator; "
                          "print(Orchestrator(sys.argv[1]).anchor.load())", done], cwd=home, env=_env(home),
                         capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr
    assert _summary(home, done)["ledger_ok"]


def test_deploy_from_the_command_line_is_idempotent_and_waits_for_a_running_orchestrator(home, done):  # noqa: F811
    v = next(r for r in _stream(home, done, "releases") if r["kind"] == "release_built")["version"]
    n = len(_stream(home, done, "releases"))
    out = _cli(home, "deploy", done)
    assert out.returncode == 0, out.stderr
    res = json.loads(out.stdout)
    assert res["version"] == v and res["deployed"] and res["mode"] == "current"
    assert len(_stream(home, done, "releases")) == n  # the same engine: no second release, no second deploy
    with open(home / "runs" / done / "orchestrator.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = _cli(home, "deploy", done)
        assert out.returncode == 2 and "orchestrator is running" in out.stderr


def test_a_rollback_requested_while_the_orchestrator_runs_waits_for_it(home, done):  # noqa: F811
    v = next(r for r in _stream(home, done, "releases") if r["kind"] == "release_built")["version"]
    before = len([r for r in _stream(home, done, "releases") if r["kind"] == "rollback_done"])
    with open(home / "runs" / done / "orchestrator.lock", "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # as a running orchestrator holds it
        out = _cli(home, "rollback", done, v, "--reason", "while running")
        assert out.returncode == 0 and "requested" in out.stdout
    req = [r for r in _stream(home, done, "control") if r["kind"] == "rollback_requested"]
    assert req[-1]["version"] == v and req[-1]["reason"] == "while running"
    assert len([r for r in _stream(home, done, "releases") if r["kind"] == "rollback_done"]) == before
    out = _cli(home, "rollback", done, v, "--reason", "after")  # the next holder serves the request, then its own
    assert out.returncode == 0, out.stderr
    reasons = [r["reason"] for r in _stream(home, done, "releases") if r["kind"] == "rollback_done"][before:]
    assert reasons == ["while running", "after"]


def test_a_run_stopped_by_its_budget_keeps_its_verdict_and_still_records_its_release(home):  # noqa: F811
    rid = _launch(home, {"model": "openai/gpt-oss-20b", "budget_usd": 40, "timeline_h": 72, "dry_run": True})
    d = _summary(home, rid)
    assert d["loop"]["stop"]["verdict"] == "budget"  # the release phase never rewrites the loop's verdict
    assert [r["verdict"] for r in _stream(home, rid, "loop") if r["kind"] == "stop"] == ["budget"]
    assert next(p for p in d["phases"] if p["name"] == "release")["state"] == "done"
    assert [r for r in _stream(home, rid, "releases") if r["kind"] == "release_built"]
    assert d["spend"]["total_usd"] <= 40 + 1e-6


def test_a_deploy_the_budget_cannot_pay_for_is_recorded_not_deployed(home):  # noqa: F811
    code = """
import sys
from arc import release
from arc.orchestrator import Halt, Orchestrator
o = Orchestrator(sys.argv[1])
o.anchor.load()
o.spec.release.deploy = True  # the run was launched with it off, so nothing is deployed yet
def broke(need_usd=0.0):
    raise Halt("budget", "no money left")
o.check = broke
res, summary = o.p_release()
o.anchor.commit()
print(res["deployed"], res["why"])
"""
    rid = _launch(home, {"model": "openai/gpt-oss-20b", "budget_usd": 40, "timeline_h": 72, "dry_run": True,
                         "release": {"deploy": False}})
    assert not [r for r in _stream(home, rid, "releases") if r["kind"] == "deploy_started"]
    out = subprocess.run([PY, "-c", code, rid], cwd=home, env=_env(home), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[0] == "False" and "budget" in out.stdout
    assert any("was not deployed: budget" in r["summary"] for r in _stream(home, rid, "decisions"))


def test_a_rollback_wins_over_a_deploy_being_checked(home, done):  # noqa: F811
    code = """
import json, sys
from arc import ledger, release
from arc.orchestrator import Orchestrator
o = Orchestrator(sys.argv[1])
o.anchor.load()
st = release.state(o.read)
cur = st["current"]
other = {k: v for k, v in st["built"][cur].items() if k not in ("kind", "t", "sha", "prev")}
other.update(version="rel-111111111111", engine_settings={"max_batch": 1})
o.rec(release.STREAM, "release_built", **other)
def serving(rel, src, interruptible=True):  # the operator's rollback arrives while the new release is probed
    ledger.append(o.rid, "control", {"kind": "rollback_requested", "version": cur, "reason": "bad canary", "by": "ci"})
    o._probe_sleep(0.01)
    raise AssertionError("the probe went on after a rollback request")
o._serving = serving
out = o.deploy("rel-111111111111")
o.anchor.commit()
print(json.dumps(out))
"""
    out = subprocess.run([PY, "-c", code, done], cwd=home, env=_env(home), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout.splitlines()[-1])["superseded"]
    recs = _stream(home, done, "releases")
    sup = [r for r in recs if r["kind"] == "deploy_superseded"]
    assert sup[-1]["version"] == "rel-111111111111" and "rollback always wins" in sup[-1]["reason"]
    assert recs[-3]["kind"] == "deploy_superseded" and recs[-1]["kind"] == "rollback_done"
    assert recs[-1]["reason"] == "bad canary" and release_current(recs) != "rel-111111111111"


def release_current(recs):
    return [r for r in recs if r["kind"] == "current"][-1]["version"]


def test_a_stop_while_a_deploy_is_being_checked_ends_the_deploy(home, done):  # noqa: F811
    code = """
import sys
from arc import release
from arc.orchestrator import Halt, Orchestrator
o = Orchestrator(sys.argv[1])
o.anchor.load()
st = release.state(o.read)
other = {k: v for k, v in st["built"][st["current"]].items() if k not in ("kind", "t", "sha", "prev")}
other.update(version="rel-222222222222", engine_settings={"max_batch": 2})
o.rec(release.STREAM, "release_built", **other)
def serving(rel, src, interruptible=True):
    raise Halt("stopped", "stop requested while a release was being checked")
o._serving = serving
stopped = []
release.modal_stop = lambda app: stopped.append(app)
o.dry = False  # a real run stops the app it had started
try:
    o._deploy_locked("rel-222222222222", {**other})
except Halt as h:
    print("halted", h.kind, stopped, release.state(o.read)["in_progress"])
o.anchor.commit()
"""
    out = subprocess.run([PY, "-c", code, done], cwd=home, env=_env(home), capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines()[-1] == "halted stopped ['arc-rel-222222222222'] None"
    last = _stream(home, done, "releases")[-1]
    assert last["kind"] == "deploy_superseded" and "the run halted" in last["reason"]


def test_a_rollback_to_a_stopped_release_deploys_it_at_once(home, done):  # noqa: F811
    """Seen live on 2026-12-03: a stopped app answers 503, as a starting one does, and the rollback would have waited out
    the whole readiness timeout before it deployed the release again."""
    code = """
import json, sys
from arc import release
from arc.orchestrator import Orchestrator
o = Orchestrator(sys.argv[1])
o.anchor.load()
cur = release.state(o.read)["current"]
o.dry = False
down = {"ok": False, "liveness": {"ok": False, "status": 503}, "auth": {"ok": True, "status": 401}, "ready": {"ok": False}}
release.serving_auth = lambda p: {}
release.check = lambda *a, **k: down
release.app_running = lambda app: sys.argv[2] == "starting"
waited, served = [], []
release.wait_ready = lambda *a, **k: waited.append(1) or {**down, "ok": True}
o._serving = lambda rel, src, interruptible=True: served.append(rel["version"]) or {"url": "https://x", "checks": {"ok": True}}
out = o.rollback(cur, "drill", "test")
o.anchor.commit()
print(json.dumps({"ok": out["ok"], "waited": len(waited), "served": len(served)}))
"""
    for state, want in (("stopped", {"ok": True, "waited": 0, "served": 1}),
                        ("starting", {"ok": True, "waited": 1, "served": 0})):
        out = subprocess.run([PY, "-c", code, done, state], cwd=home, env=_env(home), capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert json.loads(out.stdout.splitlines()[-1]) == want
