"""A run's orchestrator outlives the launcher that started it (2026-12-04 06:16: restarting the launcher's service
stopped run deepseek-v4-1-flash-h200x4-1204-060603's orchestrator, which runs.start had put in a new session but left
in the service's cgroup). The launcher is simulated by a process in a systemd scope of its own that calls runs.start;
stopping that scope is what restarting the service does to everything in its cgroup."""
from __future__ import annotations

import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from arc import runs

REPO = Path(__file__).resolve().parents[2]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    st = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()[0]
    return st != "Z"


def _launch_and_stop_launcher(tmp_path: Path, scopes: bool) -> tuple[int, str]:
    """A launcher in its own scope starts a run whose 'orchestrator' only sleeps, then the launcher's scope is stopped.
    Returns (the orchestrator's pid, its cgroup)."""
    rid = f"scope-test-{uuid.uuid4().hex[:8]}"
    (tmp_path / "runs" / rid).mkdir(parents=True)
    fake = tmp_path / "fakepy"
    fake.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/child.pid\nexec sleep 120\n")
    fake.chmod(0o755)
    unit = f"arc-test-launcher-{uuid.uuid4().hex[:8]}"
    code = (f"import sys, time; sys.path.insert(0, {str(REPO)!r}); from arc import runs; runs.PY = {str(fake)!r}; "
            f"runs.start({rid!r}); time.sleep(120)")
    env = {**os.environ, "ARC_HOME": str(tmp_path), "ARC_RUN_SCOPE": "1" if scopes else "0"}
    launcher = subprocess.Popen(["systemd-run", "--user", "--scope", "--collect", "--quiet", f"--unit={unit}", "--",
                                 sys.executable, "-c", code], env=env, cwd=str(REPO),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pid_file = tmp_path / "child.pid"
    for _ in range(300):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        time.sleep(0.1)
    pid = int(pid_file.read_text())
    subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"], capture_output=True, timeout=30)
    launcher.wait(timeout=30)
    time.sleep(0.5)
    group = Path(f"/proc/{pid}/cgroup").read_text().strip() if _alive(pid) else ""
    return pid, group


@pytest.mark.skipif(not runs.systemd_scopes(), reason="no systemd user manager on this host")
def test_a_started_run_outlives_a_restart_of_the_launchers_service(tmp_path):
    pid, group = _launch_and_stop_launcher(tmp_path, scopes=True)
    try:
        assert _alive(pid), "the run's orchestrator died with the launcher's scope"
        assert "arc-run-scope-test-" in group and group.rstrip().endswith("-1.scope")
    finally:
        if _alive(pid):
            os.kill(pid, 15)


@pytest.mark.skipif(not runs.systemd_scopes(), reason="no systemd user manager on this host")
def test_without_a_scope_of_its_own_the_run_dies_with_the_launcher(tmp_path):
    """The failure the scope prevents: a new session alone does not leave the launcher's cgroup."""
    pid, _ = _launch_and_stop_launcher(tmp_path, scopes=False)
    assert not _alive(pid)


def test_the_scope_name_counts_the_runs_starts_and_the_fallback_is_a_plain_spawn(tmp_path, monkeypatch):
    from arc import ledger
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / "runs" / "r1").mkdir(parents=True)
    assert runs.scope_name("r1") == "arc-run-r1-1"
    ledger.append("r1", "control", {"kind": "orchestrator_start", "pid": 1})
    assert runs.scope_name("r1") == "arc-run-r1-2"
    monkeypatch.setenv(runs.SCOPE_ENV, "0")
    assert runs.systemd_scopes() is False
    seen = {}
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(runs.subprocess, "Popen", lambda cmd, **kw: seen.setdefault("cmd", cmd) and type("P", (), {"pid": 7})())
    assert runs.start("r1") == 7 and seen["cmd"][0] == runs.PY
