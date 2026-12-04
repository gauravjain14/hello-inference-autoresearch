"""The driver/agent sandbox split (arc/kar_spool/queue.py, client.py, split.py), CPU only.

The agent's view is arc/sandbox_nest.py --kar-agent where the tree has it, else kar_spool_nest_fake.py (the same
mounts). The end-to-end test runs a lane's `check` (kar's lint, smoke and check: what `kar eval` runs) from an agent
in its view, through the split queue, the driver's arc-spool backend and the fake orchestrator.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_kar_spool_split.py --basetemp=<fresh path>
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

from arc import ledger
from arc.kar_spool import install

install.install()

from kar.backends import gate  # noqa: E402
from kar.run.session import DEFAULTS, Run  # noqa: E402
from kar.run.store import write_json  # noqa: E402

from arc.kar_spool import client, credentials, mode, queue, split  # noqa: E402
from kar_spool_fake import FakeOrchestrator, new_key  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TOY = Path(install.kar_repo()) / "tasks" / "toy" / "rmsnorm"
ARC_RUN, ARC_AGENT = "r-split", "lane-k1"
LANE_P_NEST = REPO / "arc" / "sandbox_nest.py"
NEST = LANE_P_NEST if LANE_P_NEST.exists() else Path(__file__).with_name("kar_spool_nest_fake.py")
needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="the agent's view needs bubblewrap")
H = {"title": "t", "target": "all", "mechanism": "m", "evidence": "e", "predicted_gain_pct": 10, "arithmetic": "a",
     "bound_test": "b"}


def kar_run(tmp_path, backend=None) -> Run:
    """A kar run folder with state and no GPU work done (as kar's own tests make one), and a build lane."""
    root = tmp_path / "run"
    for d in ("ledger", "candidates/c0000", "evidence", "milestones", "agents", "gpu"):
        (root / d).mkdir(parents=True)
    for d in ("task", "evidence", "candidates", "lanes", "queue", "notes", "survey"):
        (root / "ws" / d).mkdir(parents=True)
    (root / "candidates/c0000/kernel.py").write_text("from reference import reference as kernel_fn\n")
    write_json(str(root / "run.json"), {**DEFAULTS, "task_root": str(TOY), "freeze": {}, "gpu_name": "test",
                                        "arch": "sm_00", "harness": "", "task_name": "rmsnorm_bf16", "layout": 2,
                                        "target_sol": 0.95, "lanes": 2, "survey": 0, "backend": backend})
    write_json(str(root / "state.json"), {
        "v": 2, "phase": "running", "cycle": 1, "planned": False, "best": "c0000", "best_sol": 0.9,
        "best_score": 1.0, "best_history": [], "hyps": [], "lanes": {}, "inbox": {}, "next_lane": 1, "next_cand": 1,
        "next_hyp": 1, "since_keep": 0, "plateaus": 0, "plateau_note": "", "submits": 0, "milestones": 0,
        "milestone_base": "c0000", "survey": None, "stack": [], "audited": ["c0000"], "to_audit": [],
        "plan_failures": {}, "target_met": None, "done_reason": None, "started": "2026-12-02T00:00:00",
        "started_ts": time.time(), "driver": None, "baseline": "c0000"})
    for f in ("facts.md", "dead_ends.md"):
        (root / "ledger" / f).write_text("")
    run = Run(str(root))
    plan_lane, _ = run.assign("h")
    p = run.w("lanes", plan_lane["id"], "plan.json")
    Path(p).write_text(json.dumps({"hypotheses": [H, {**H, "title": "x"}]}))
    run.plan(plan_lane["id"], p)
    return run


@pytest.fixture
def driver(tmp_path, monkeypatch):
    """This process as kar's driver in dev mode: the split installed, its queue served, an ARC home in tmp."""
    split.install()
    home = tmp_path / "arc"
    (home / "runs" / ARC_RUN / "spool" / ARC_AGENT).mkdir(parents=True)
    (home / "runs" / ARC_RUN / "ledger").mkdir(parents=True)
    monkeypatch.setattr(ledger, "ROOT", home)
    monkeypatch.setattr(gate, "LOCKS", str(tmp_path / "locks"))
    monkeypatch.setenv("HOME", str(tmp_path / "driver-home"))
    monkeypatch.setattr(credentials, "config_files", lambda: [str(tmp_path / "driver-home" / ".modal.toml")])
    for k in credentials.ENV:
        monkeypatch.delenv(k, raising=False)
    for k, v in (("ARC_HOME", str(home)), ("ARC_RUN", ARC_RUN), ("ARC_AGENT", ARC_AGENT), (mode.ENV, "1"),
                 (split.NEST_ENV, str(NEST))):
        monkeypatch.setenv(k, v)
    return home


def serving(run: Run):
    """Start queue.serve (the patched kar.run.server.serve) for `run`; returns its stop event."""
    from kar.run import server
    assert server.serve is queue.serve
    stop = threading.Event()
    threading.Thread(target=server.serve, args=(run.root, stop), daemon=True).start()
    deadline = time.time() + 10
    while not client_serving(Path(run.w("queue", "out"))) and time.time() < deadline:
        time.sleep(0.05)
    return stop


def lane_of(run: Run) -> str:
    lane, _ = run.assign("h2")
    return lane["id"]


# ---- the queue -----------------------------------------------------------------------------------------------------

def _answer(qout: Path, rid: str, timeout: float = 30) -> dict | None:
    deadline = time.time() + timeout
    while not (qout / f"{rid}.res.json").exists() and time.time() < deadline:
        time.sleep(0.05)
    return json.loads((qout / f"{rid}.res.json").read_text()) if (qout / f"{rid}.res.json").exists() else None


def test_the_driver_answers_a_lane_from_its_inbox_only(driver, tmp_path):
    run = kar_run(tmp_path)
    lid = lane_of(run)
    qin, qout = queue.folders(run.w())
    (qin / lid).mkdir(parents=True, exist_ok=True)
    stop = serving(run)
    try:
        rid = f"{lid}-20261202-000000-0000aaaa"
        write_json(str(qin / lid / f"{rid}.req.json"), {"argv": ["board"], "cwd": run.w()})
        res = _answer(qout, rid)
        assert res and res["code"] == 0 and res["out"].startswith("# Board"), res
        assert (qin / lid / f"{rid}.done.json").exists()
        # a request filed in this lane's inbox under another lane's id is set aside, never answered
        other = "L99-20261202-000000-0000bbbb"
        write_json(str(qin / lid / f"{other}.req.json"), {"argv": ["board"]})
        deadline = time.time() + 10
        while not (qin / lid / f"{other}.refused").exists() and time.time() < deadline:
            time.sleep(0.05)
        assert (qin / lid / f"{other}.refused").exists() and _answer(qout, other, timeout=1) is None
        # what is not a request gets an answer saying so
        bad = f"{lid}-20261202-000000-0000cccc"
        (qin / lid / f"{bad}.req.json").write_text("not json")
        assert _answer(qout, bad)["code"] == 2
    finally:
        stop.set()
    deadline = time.time() + 10
    while client_serving(qout) and time.time() < deadline:
        time.sleep(0.05)
    assert not client_serving(qout)                                          # a stopped driver's heartbeat is stale


def client_serving(qout: Path) -> bool:
    try:
        return time.time() - json.loads((qout / "server.json").read_text())["t"] < queue.FRESH_S
    except (OSError, ValueError, KeyError):
        return False


# ---- the client and the lane tool ----------------------------------------------------------------------------------

def test_with_a_stale_heartbeat_the_client_fails_closed(tmp_path, capsys):
    ws = tmp_path / "ws"
    (ws / "queue" / "out").mkdir(parents=True)
    (ws / "queue" / "in" / "L01").mkdir(parents=True)
    write_json(str(ws / "queue" / "out" / "server.json"), {"pid": 1, "t": time.time() - 60})
    assert client.main([str(ws), "L01", "check", "cand.py"]) == 3
    assert "not serving this run" in capsys.readouterr().out
    assert list((ws / "queue" / "in" / "L01").iterdir()) == []            # no request was left behind
    assert client.main([str(tmp_path / "no-such-ws"), "L01", "board"]) == 3   # no heartbeat at all


def test_a_lanes_tool_is_a_client_of_the_split_queue(driver, tmp_path, capsys):
    run = kar_run(tmp_path)
    lid = lane_of(run)
    tool = Path(run.w("lanes", lid, "kar")).read_text()
    assert f"-I {split.CLIENT}" in tool and f" {lid} " in tool and os.path.isdir(run.w("queue", "in", lid))
    run._shim(run.w("kar"))                                                 # the workspace's own ./kar
    assert "lane's tool" in Path(run.w("kar")).read_text()
    stop = serving(run)
    try:
        r = subprocess.run([run.w("lanes", lid, "kar"), "board"], cwd=run.w(), capture_output=True, text=True,
                           timeout=60)
        assert r.returncode == 0 and r.stdout.startswith("# Board"), r.stdout + r.stderr
        assert client.main([run.w(), lid, "wait"]) == 0                    # the lane's last request, again
    finally:
        stop.set()
    assert capsys.readouterr().out.startswith("# Board")


# ---- the agents ----------------------------------------------------------------------------------------------------

def test_an_agent_runs_in_its_lanes_view_with_its_own_home(driver, tmp_path):
    run = kar_run(tmp_path)
    lid = lane_of(run)
    from kar.agents import drive
    cmd, env, _, _ = drive.command("claude", None, "do it", "p.md", run.w(), lane=lid, tool=f"./lanes/{lid}/kar")
    home = run.w("home", lid)
    assert cmd[:11] == [sys.executable, "-I", str(NEST), "--kar-agent", run.root, lid, "--home", home,
                        "--ro", str(REPO / "arc"), "--"]
    assert cmd[11] == "claude" and env["HOME"] == home and os.path.isdir(home)
    with pytest.raises(RuntimeError, match="no lane"):
        drive.command("claude", None, "write a task", "p.md", run.w())


def test_a_kar_whose_queue_tool_or_agent_command_changed_is_refused():
    from types import SimpleNamespace
    split.install()
    k = split.kar_originals
    server, drive = SimpleNamespace(serve=k["serve"]), SimpleNamespace(command=k["command"])
    session = SimpleNamespace(Run=SimpleNamespace(_shim=k["_shim"]))
    split.check_kar(server, session, drive)
    with pytest.raises(RuntimeError, match="serve changed shape"):
        split.check_kar(SimpleNamespace(serve=lambda root, stop=None: None), session, drive)
    with pytest.raises(RuntimeError, match="_shim changed shape"):
        split.check_kar(server, SimpleNamespace(Run=SimpleNamespace(_shim=lambda self, path: None)), drive)
    with pytest.raises(RuntimeError, match="command changed shape"):
        split.check_kar(server, session, SimpleNamespace(command=lambda agent, ws, lane="": None))


# ---- the agent's view ----------------------------------------------------------------------------------------------

AGENT = r'''
import json, os, subprocess, sys
lane, run = sys.argv[1], sys.argv[2]
out = {}
r = subprocess.run([f"./lanes/{lane}/kar", "board"], capture_output=True, text=True)
out["board"] = [r.returncode, r.stdout.startswith("# Board")]
def attempt(name, fn):
    try:
        fn()
        out[name] = "allowed"
    except OSError as e:
        out[name] = type(e).__name__
attempt("forge an answer", lambda: open("queue/out/forged.res.json", "w").write("{}"))
attempt("forge the heartbeat", lambda: open("queue/out/server.json", "w").write("{}"))
attempt("write another lane's inbox", lambda: open("queue/in/L99/x.req.json", "w").write("{}"))
attempt("read the run's state", lambda: open(os.path.join(run, "state.json")).read())
attempt("write its own lane", lambda: open(f"lanes/{lane}/note.txt", "w").write("ok"))
print(json.dumps(out))
'''


@needs_bwrap
def test_an_agent_in_its_view_uses_its_lane_tool_and_cannot_forge_answers(driver, tmp_path):
    run = kar_run(tmp_path)
    lid = lane_of(run)
    os.makedirs(run.w("queue", "in", "L99"), exist_ok=True)
    stop = serving(run)
    try:
        from kar.agents import drive
        agent = Path(run.w("lanes", lid, "agent.py"))           # in the lane folder: the agent's view has it
        agent.write_text(AGENT)
        cmd, env, _, _ = drive.command("claude", f"{sys.executable} {agent} {lid} {run.root}", "x", "p.md", run.w(),
                                       lane=lid)
        r = subprocess.run(cmd, cwd=run.w(), env={**os.environ, **env}, capture_output=True, text=True, timeout=120)
    finally:
        stop.set()
    assert r.stdout.strip(), r.stderr
    seen = json.loads(r.stdout.strip().splitlines()[-1])
    assert seen["board"] == [0, True], r.stdout + r.stderr
    assert seen["forge an answer"] != "allowed" and seen["forge the heartbeat"] != "allowed"
    assert seen["write another lane's inbox"] != "allowed" and seen["read the run's state"] != "allowed"
    assert seen["write its own lane"] == "allowed"
    assert not os.path.exists(run.w("queue", "out", "forged.res.json"))


@needs_bwrap
@pytest.mark.skipif(not LANE_P_NEST.exists(), reason="the refusal is lane P's arc/sandbox_nest.py's own")
def test_the_view_cannot_be_built_inside_an_ordinary_lane_sandbox(tmp_path):
    """An ordinary lane sandbox forbids user namespaces (arc/sandbox_exec.py), so no nested view starts there."""
    from arc import sandbox
    (tmp_path / "run" / "ws").mkdir(parents=True)
    inner = [sys.executable, "-I", str(LANE_P_NEST), "--kar-agent", str(tmp_path / "run"), "L01", "--", "/bin/true"]
    argv = sandbox.build([REPO, tmp_path], [], tmp_path, inner, {})
    r = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0, r.stdout + r.stderr


# ---- end to end ----------------------------------------------------------------------------------------------------

@needs_bwrap
def test_a_lanes_check_runs_through_the_split_queue_and_the_spool(driver, tmp_path):
    """An agent in its view runs `./lanes/<lane>/kar check cand.py`; the driver runs kar's lint, smoke and check on
    the arc-spool backend; the fake orchestrator answers its GPU jobs."""
    key = new_key(driver / "runs" / ARC_RUN / "keys")
    run = kar_run(tmp_path, backend={"kind": "arc-spool", "gpu": "H200", "poll_s": 0.05})
    lid = lane_of(run)
    stop = serving(run)
    try:
        with FakeOrchestrator(driver, ARC_RUN, key, tmp_path / f"scratch-{uuid.uuid4().hex[:6]}") as f:
            from kar.agents import drive
            cmd, env, _, _ = drive.command("claude", f"./lanes/{lid}/kar check lanes/{lid}/cand.py", "x", "p.md",
                                           run.w(), lane=lid)
            r = subprocess.run(cmd, cwd=run.w(), env={**os.environ, **env}, capture_output=True, text=True,
                               timeout=300)
    finally:
        stop.set()
    assert r.returncode == 0 and "accept" in r.stdout, r.stdout + r.stderr
    assert [q["args"]["name"].split("-")[1] for q in f.requests] == ["smoke", "check"]
