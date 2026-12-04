"""A bench session's record names the commit it ran: a snapshot's own, not the main checkout's HEAD around it
(infra/bench/launch.py commit_of; the release-hosttier gate's first session recorded commit ef8327fb, main's HEAD, while
it ran snapshot ef2a04f5; the first fix read the record's top level and the acceptance check still recorded main's
28e8051d while running 10e0e1ad)."""
import json
import subprocess

from infra.bench import launch


def test_a_snapshot_names_its_own_commit_and_its_engines(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    code, eng = tmp_path / "state" / "snapshots" / ("a" * 40), tmp_path / "state" / "snapshots" / ("b" * 40)
    code.mkdir(parents=True)
    eng.mkdir(parents=True)
    # the record exactly as snapshot.run_from_snapshot writes it: {"code": make(root), "engine": make(engine)}
    monkeypatch.setenv("ARC_SNAPSHOT", json.dumps({"code": {"path": str(code), "commit": "a" * 40, "dirty": []},
                                                   "engine": {"path": str(eng), "commit": "b" * 40, "dirty": ["x"]}}))
    assert launch.commit_of(code) == "a" * 8
    assert launch.commit_of(eng) == "b" * 8 + "+dirty"


def test_outside_a_snapshot_it_is_the_checkouts_head(tmp_path, monkeypatch):
    monkeypatch.delenv("ARC_SNAPSHOT", raising=False)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q",
                    "--allow-empty", "-m", "x"], check=True)
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    assert launch.commit_of(tmp_path) == head


def test_the_record_run_from_snapshot_writes_is_the_one_read(tmp_path, monkeypatch):
    from infra.launcher import snapshot
    captured = {}
    monkeypatch.delenv("ARC_SNAPSHOT", raising=False)
    monkeypatch.setattr(snapshot, "make", lambda tree, reason=None: {"path": str(tmp_path), "commit": "c" * 40,
                                                                     "dirty": []})
    monkeypatch.setattr(snapshot.os, "chdir", lambda p: None)
    monkeypatch.setattr(snapshot.os, "execve", lambda exe, argv, env: captured.update(env=env))
    snapshot.run_from_snapshot("x", [], tmp_path)
    monkeypatch.setenv("ARC_SNAPSHOT", captured["env"]["ARC_SNAPSHOT"])
    assert launch.commit_of(tmp_path) == "c" * 8
