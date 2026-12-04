"""arc-spool against the real orchestrator side, dry: Orchestrator.ingest_spools and serve_jobs (intake, input
snapshots, scheduling, cancel, signed verdicts), arc/gpu_jobs.py and the local driver infra/launcher/gpu_job.py (a
bubblewrap box with no GPU and no network). A dry run takes no GPU lease and uses no Modal.

The orchestrator runs in a process of its own with an ARC home, an anchor home and a HOME in tmp, so nothing reaches
the repository's runs/ or state/. kar's worker needs CUDA and the box has none, so jobs wrap it in a CPU stand-in
through kar's prefix_fn (the hook kar's profilers use); everything between the backend and that worker is real.
Skipped where that code (arc/gpu_jobs.py) is not in the tree.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_kar_spool_orchestrator.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from arc.kar_spool import install

pytestmark = [pytest.mark.skipif(importlib.util.find_spec("arc.gpu_jobs") is None,
                                 reason="the orchestrator's GPU-job side (arc/gpu_jobs.py) is not in this tree"),
              pytest.mark.skipif(shutil.which("bwrap") is None, reason="the local driver needs bubblewrap")]

install.install()

from kar.backends import gate, remote  # noqa: E402

from arc.kar_spool import credentials, mode, spool, verdict  # noqa: E402
from kar_spool_fake import LIMITS, cpu_worker, toy_job  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RUN, AGENT = "r-orch", "lane-k1"

# The orchestrator's side: one run (dry), one lane agent, its spool served until the stop file appears and its last
# job has ended.
SERVE = r'''
import sys, time
from arc import ledger
from arc.orchestrator import Orchestrator
from arc.spec import RunSpec
rid, agent, clone = sys.argv[1:4]
run = ledger.ROOT / "runs" / rid
(run / "spool" / agent).mkdir(parents=True)
(run / "spec.json").write_text(RunSpec(model="openai/gpt-oss-20b", dry_run=True).model_dump_json())
ledger.append(rid, "agents", {"kind": "agent_start", "agent": agent, "lane": "kernels", "worktree": clone})
o = Orchestrator(rid)
while not (run / "stop-serving").exists() or o.lane_jobs:
    o.ingest_spools()
    o.serve_jobs()
    time.sleep(0.2)
'''


@pytest.fixture
def orchestrator(tmp_path, monkeypatch):
    """The orchestrator serving AGENT's spool in its own ARC home; this process plays the lane's sandbox."""
    home = tmp_path / "arc"
    home.mkdir()
    for d in ("arc", "infra"):            # the driver runs `python -m infra.launcher.gpu_job` from the ARC home
        (home / d).symlink_to(REPO / d)
    env = {**os.environ, "ARC_HOME": str(home), "ARC_ANCHOR_HOME": str(tmp_path / "anchors"),
           "ARC_WT_ROOT": str(tmp_path / "worktrees"), "HOME": str(tmp_path / "orchestrator-home"),
           "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"}
    log = open(tmp_path / "orchestrator.log", "wb")
    p = subprocess.Popen([sys.executable, "-c", SERVE, RUN, AGENT, str(tmp_path / "clone")], cwd=home, env=env,
                         stdout=log, stderr=subprocess.STDOUT)
    key = home / "runs" / RUN / "keys" / "job_verdict.pub"
    deadline = time.time() + 60
    while not key.exists() and p.poll() is None and time.time() < deadline:
        time.sleep(0.1)
    assert key.exists(), (tmp_path / "orchestrator.log").read_text()
    key.chmod(0o444)                      # the lane's sandbox mounts keys/ read-only
    key.parent.chmod(0o555)
    monkeypatch.setattr(gate, "LOCKS", str(tmp_path / "locks"))
    monkeypatch.setenv("HOME", str(tmp_path / "lane-home"))
    monkeypatch.setattr(credentials, "config_files", lambda: [str(tmp_path / "lane-home" / ".modal.toml")])
    # the orchestrator shares this machine here; a lane's sandbox never mounts its state folder
    monkeypatch.setattr(credentials, "orchestrator_states", lambda: [str(tmp_path / "not-mounted")])
    for k in credentials.ENV:
        monkeypatch.delenv(k, raising=False)
    for k, v in (("ARC_HOME", str(home)), ("ARC_RUN", RUN), ("ARC_AGENT", AGENT), (mode.ENV, "1")):
        monkeypatch.setenv(k, v)       # dev mode: keys/ is read-only here by its permissions, not by a mount
    try:
        yield home
    finally:
        (home / "runs" / RUN / "stop-serving").touch()
        try:
            p.wait(120)
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait(30)
        log.close()


def backend(**opts):
    return install.make({"kind": "arc-spool", "gpu": "H200", "poll_s": 0.1, **opts})


def jobs(home: Path) -> list[dict]:
    return spool.Spool(home, RUN, AGENT).records("jobs")


def test_a_job_through_the_orchestrator(orchestrator, tmp_path):
    res = backend().run(toy_job(tmp_path, "kernel = 'orchestrated'\n"), str(tmp_path / "job"), LIMITS, 30,
                        prefix_fn=cpu_worker)
    assert res["status"] == "accept" and res["seen"] == "kernel = 'orchestrated'\n", res
    assert res["spool"]["status"] == "ok" and res["spool"]["simulated"] is True
    [asked] = [r for r in jobs(orchestrator) if r.get("kind") == "job_requested"]
    trace = json.loads((tmp_path / "job" / "spool.json").read_text())
    assert asked["request_sha256"] == trace["request_sha256"] and asked["inputs_sha256"] == trace["inputs_sha256"]
    assert trace["verdict"]["mac"] and trace["verdict"]["sig"]       # the orchestrator's HMAC and Ed25519 signature


def test_the_orchestrators_intake_refusals_raise(orchestrator, tmp_path):
    with pytest.raises(remote.BackendError, match="image must be one of"):
        backend(image="no-such-image").run(toy_job(tmp_path), str(tmp_path / "job1"), LIMITS, 30)
    with pytest.raises(remote.BackendError, match="GPU-job cap"):
        backend(max_usd=25).run(toy_job(tmp_path), str(tmp_path / "job2"), LIMITS, 30)


def test_a_cancelled_job_is_collected_and_its_verdict_checks(orchestrator, tmp_path):
    """kar stop: the backend writes a cancel line; the orchestrator's driver sends SIGTERM, the entry packs what the
    job wrote, and the signed `cancelled` verdict lists it."""
    b = backend()
    out = {}
    t = threading.Thread(target=lambda: out.update(res=b.run(toy_job(tmp_path, "FAKE_HANG = 1\n"),
                                                             str(tmp_path / "job"), LIMITS, 30, prefix_fn=cpu_worker)))
    t.start()
    deadline = time.time() + 60
    while not any(r.get("kind") == "job_started" for r in jobs(orchestrator)) and time.time() < deadline:
        time.sleep(0.1)
    time.sleep(2)                         # the fake worker reaches its hanging phase
    b.cancel_all("kar stop")
    t.join(30)
    assert out["res"]["status"] == "error" and "cancelled: kar stop" in out["res"]["reason"], out
    deadline = time.time() + 90
    while not any(r.get("kind") == "job_verdict" for r in jobs(orchestrator)) and time.time() < deadline:
        time.sleep(0.2)
    [rec] = [r for r in jobs(orchestrator) if r.get("kind") == "job_verdict"]
    trace = json.loads((tmp_path / "job" / "spool.json").read_text())
    assert rec["status"] == "cancelled", rec
    verdict.check(rec, b.key, request=rec["request"], agent=AGENT, request_sha256=trace["request_sha256"],
                  inputs_sha256=trace["inputs_sha256"])
    folder = verdict.output(rec, b.spool.results(rec["request"]), "job.tar.gz")
    remote.unpack(folder, str(tmp_path / "back"))
    assert "shape slow" in (tmp_path / "back" / "progress").read_text()


def test_info_in_a_box_without_a_gpu(orchestrator):
    """The info job runs through the orchestrator's driver; a dry box has no GPU, so there is nothing to report."""
    with pytest.raises(remote.BackendError, match="found no GPU"):
        backend().info()
