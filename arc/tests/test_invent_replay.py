"""The lever-invention replay harness (arc/invent_replay.py): the snapshot holds nothing dated at or after its cutoff,
the agents see only their own folder, quotes are checked against the snapshot, and the bar is computed as designed.
CPU only: every agent launch here is captured, never run."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from arc import invent_replay as R

CUT = "2026-12-03T10:00:00-0800"


def _git(cwd: Path, *a: str) -> str:
    return subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *a], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout.strip()


def _mtime(p: Path, iso: str) -> None:
    ts = R.parse_t(iso).timestamp()
    os.utime(p, (ts, ts))


@pytest.fixture
def world(tmp_path):
    """A repository with one commit, two homes holding copies of a run's records, and a KB store."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "docs").mkdir()
    (repo / "docs" / "note.md").write_text("the engine saves a snapshot at reply ends\n")
    _git(repo, "add", "docs")
    _git(repo, "commit", "-qm", "c1")
    commit = _git(repo, "rev-parse", "HEAD")
    homes = [tmp_path / "home-a", tmp_path / "home-b"]
    for i, h in enumerate(homes):
        led = h / "runs" / "r1" / "ledger"
        led.mkdir(parents=True)
        (led / "points.jsonl").write_text("\n".join([
            json.dumps({"t": "2026-12-03T09:00:00-0800", "kind": "p", "v": 1}),
            json.dumps({"t": f"2026-12-03T09:3{i}:00-0800", "kind": "p", "v": 10 + i}),
            json.dumps({"t": "2026-12-03T11:00:00-0800", "kind": "p", "v": "later"}),
        ]) + "\n")
        res = h / "runs" / "r1" / "result.json"
        res.write_text(json.dumps({"home": i}))
        _mtime(res, "2026-12-03T09:10:00-0800" if i == 0 else "2026-12-03T09:20:00-0800")
    late = homes[0] / "runs" / "r1" / "late.json"
    late.write_text("{}")
    _mtime(late, "2026-12-03T10:30:00-0800")
    big = homes[1] / "runs" / "r1" / "big.bin"
    big.write_bytes(b"x" * 64)
    _mtime(big, "2026-12-03T09:00:00-0800")
    store = tmp_path / "kb.jsonl"
    store.write_text("\n".join(json.dumps({"rec": {"t": t, "id": i}, "prev": "0", "sha": i}) for t, i in
                               (("2026-12-03T09:00:00-0800", "before"), ("2026-12-03T10:05:00-0800", "after"))) + "\n")
    case = {"id": "c", "kind": "case", "cutoff": CUT, "code_commit": commit, "records": ["runs/r1"],
            "trigger": "x", "truth": {"expected": "lever"}}
    return {"repo": repo, "homes": homes, "store": store, "case": case, "tmp": tmp_path}


def test_the_snapshot_holds_only_what_existed_before_the_cutoff(world, monkeypatch):
    monkeypatch.setattr(R, "FILE_CAP", 32)
    out = world["tmp"] / "snap"
    man = R.cut(world["case"], out, where=world["homes"], refs={}, kb_store=world["store"], repo=world["repo"])
    led = (out / "records" / "runs" / "r1" / "ledger" / "points.jsonl").read_text()
    assert '"later"' not in led and led.count("\n") == 3  # the union of both copies' lines before the cutoff
    assert json.loads((out / "records" / "runs" / "r1" / "result.json").read_text()) == {"home": 1}  # newest copy
    assert not (out / "records" / "runs" / "r1" / "late.json").exists()  # written after the cutoff
    assert not (out / "records" / "runs" / "r1" / "big.bin").exists()
    assert any(x["path"].endswith("big.bin") for x in man["left_out"])
    assert [json.loads(x)["id"] for x in (out / "kb_store.jsonl").read_text().splitlines()] == ["before"]
    assert (out / "code" / "docs" / "note.md").exists() and not (out / "code" / ".git").exists()  # no history
    assert man["leak_check"] == [] and not os.access(out / "kb_store.jsonl", os.W_OK)
    with pytest.raises(FileExistsError):
        R.cut(world["case"], out, where=world["homes"], refs={}, kb_store=world["store"], repo=world["repo"])


def test_quotes_are_checked_against_the_snapshot(world):
    out = world["tmp"] / "snap"
    R.cut(world["case"], out, where=world["homes"], refs={}, kb_store=world["store"], repo=world["repo"])
    ans = {"verdict": "levers", "levers": [{"lever": "x", "evidence": [
        {"path": "code/docs/note.md", "quote": "saves a  snapshot\nat reply ends"},
        {"path": "code/docs/note.md", "quote": "every N tokens"},
        {"path": "../repo/docs/note.md", "quote": "snapshot"}]}],
           "artifact": {"evidence": [{"path": "records/runs/r1/result.json", "quote": "\"home\": 1"}]}}
    got = R.check_evidence(ans, out)
    assert [g["ok"] for g in got] == [True, False, False, True]
    assert got[2]["why"] == "outside the snapshot"


def test_answers_are_read_from_the_final_message():
    assert R.parse_answer('{"verdict": "artifact"}') == {"verdict": "artifact"}
    assert R.parse_answer('Here it is:\n```json\n{"verdict": "levers", "levers": []}\n```') == \
        {"verdict": "levers", "levers": []}
    assert R.parse_answer("no json here") is None and R.parse_answer(None) is None


def test_the_bar_counts_a_case_found_in_two_of_three_runs_and_every_control():
    def row(case, kind, **s):
        return {"case": case, "kind": kind, "run": 1, "verdict": "levers", "evidence_ok": 1, "evidence_checked": 1,
                "score": s, "inventor": {"cost_usd": 2.0, "wall_s": 600}, "grader": {"cost_usd": 0.5}}
    good = dict(mechanism=2, evidence=1, rank=1)
    rows = [row("a", "case", **good), row("a", "case", **good), row("a", "case", mechanism=1, evidence=2, rank=1),
            row("b", "case", **good), row("b", "case", mechanism=2, evidence=0, rank=1), row("b", "case", **good),
            row("c", "case", **good), row("c", "case", **good), row("c", "case", **good),
            row("x", "control", control_pass=True), row("x", "control", control_pass=True),
            row("x", "control", control_pass=False)]
    assert [R.found(r) for r in rows[:6]] == [True, True, False, True, False, True]
    assert R.found(row("d", "case", mechanism=2, evidence=2, rank=4)) is False  # matched, but not in the top 3


def test_report_reads_the_replay_records(tmp_path, monkeypatch):
    monkeypatch.setattr(R.ledger, "ROOT", tmp_path)
    (tmp_path / "runs" / "rr").mkdir(parents=True)
    rows = []
    for case, kind, n in (("a", "case", 3), ("b", "case", 1), ("c", "case", 2), ("d", "case", 2), ("x", "control", 2)):
        for i in range(3):
            ok = i < n
            s = ({"control_pass": ok} if kind == "control" else
                 {"mechanism": 2 if ok else 0, "evidence": 2, "rank": 1 if ok else None})
            rows.append({"case": case, "kind": kind, "run": i + 1, "verdict": "levers", "evidence_ok": 1,
                         "evidence_checked": 2, "score": s, "inventor": {"cost_usd": 3.0, "wall_s": 900},
                         "grader": {"cost_usd": 1.0}})
    (tmp_path / "runs" / "rr" / "replay.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rep = R.report("rr")
    assert rep["a"]["pass"] and not rep["b"]["pass"] and rep["c"]["pass"] and rep["x"]["pass"]
    assert rep["_bar"]["cases_found"] == 3 and rep["_bar"]["meets_bar"] is True
    assert rep["a"]["cost_usd"] == 12.0 and rep["a"]["cost_per_run_usd"] == 4.0


def test_an_agent_sees_its_folder_and_nothing_of_the_repository(tmp_path, monkeypatch):
    """The launch mounts the snapshot (read-only), the Claude binary and the proxy shim; its own folder and HOME are
    the only writable paths; the repository and the operator's state are not mounted."""
    monkeypatch.setattr(R.ledger, "ROOT", tmp_path)
    snap = tmp_path / "snap"
    snap.mkdir()
    seen = {}

    class FakeProxy:
        socket_path = tmp_path / "p.sock"

    monkeypatch.setattr(R.model_proxy, "start", lambda *a, **k: FakeProxy())

    def fake_argv(ro, rw, cwd, cmd, env, ro_inside=None, model_socket=None, userns=False):
        seen.update(ro=[str(x) for x in ro], rw=[str(x) for x in rw], cmd=cmd, env=env)
        return ["true"]

    monkeypatch.setattr(R.sandbox, "argv", fake_argv)

    class FakePopen:
        pid = 4242

        def __init__(self, argv, **kw):
            seen["popen"] = argv

    monkeypatch.setattr(R.subprocess, "Popen", FakePopen)
    meter = R.caps.ApiMeter(tmp_path / "spend.jsonl", 5, 10)
    R.launch("rr", "inv-x", "brief", snap, 5.0, meter)
    assert seen["ro"][0] == str(snap) and len(seen["ro"]) == 3
    assert not any(str(R.agents.ROOT) in x and x.endswith("/arc") for x in seen["ro"])
    assert all(str(tmp_path / "runs" / "rr" / "agents" / "inv-x") in x for x in seen["rw"])
    assert "--allowedTools" in seen["cmd"] and "Bash" not in seen["cmd"][seen["cmd"].index("--allowedTools") + 1:
                                                                        seen["cmd"].index("--disallowedTools")]


def test_the_inventors_python_is_the_only_shell_it_gets(tmp_path, monkeypatch):
    """Replay 2's CPU sandbox: python3 is allowed, every other Bash command stays denied by omission, the web stays
    denied, and the only mounted folder is still the snapshot."""
    monkeypatch.setattr(R.ledger, "ROOT", tmp_path)
    snap = tmp_path / "snap"
    snap.mkdir()
    seen = {}

    class FakeProxy:
        socket_path = tmp_path / "p.sock"

    monkeypatch.setattr(R.model_proxy, "start", lambda *a, **k: FakeProxy())
    monkeypatch.setattr(R.sandbox, "argv", lambda ro, rw, cwd, cmd, env, **k: seen.update(ro=ro, cmd=cmd) or ["true"])

    class FakePopen:
        pid = 1

        def __init__(self, argv, **kw):
            pass

    monkeypatch.setattr(R.subprocess, "Popen", FakePopen)
    R.launch("rr", "inv-y", "brief", snap, 5.0, R.caps.ApiMeter(tmp_path / "s.jsonl", 5, 10), python=True)
    cmd = seen["cmd"]
    allowed = cmd[cmd.index("--allowedTools") + 1: cmd.index("--disallowedTools")]
    denied = cmd[cmd.index("--disallowedTools") + 1: cmd.index("--setting-sources")]
    assert set(allowed) == {"Read", "Glob", "Grep", *R.PYTHON_TOOLS}
    assert "Bash" not in denied and {"WebFetch", "WebSearch", "Edit", "Write"} <= set(denied)
    assert [str(x) for x in seen["ro"]][0] == str(snap) and len(seen["ro"]) == 3


def test_a_case_graded_on_its_decisive_check_and_other_gaps_quotes():
    """Case 2a (the deciding measurement did not exist yet) is found when the answer proposes it; quotes in
    `other_gaps` are checked like the verdict's."""
    base = {"case": "c2a", "kind": "case", "run": 1, "grading": "decisive_check"}
    assert R.found({**base, "score": {"decisive_check": True, "mechanism": 0, "rank": None}}) is True
    assert R.found({**base, "score": {"decisive_check": False, "mechanism": 2, "evidence": 2, "rank": 1}}) is False
    q = R._quotes({"verdict": "artifact", "other_gaps": [{"evidence": [{"path": "a", "quote": "b"}]}],
                   "beyond_reference": [{"evidence": [{"path": "c", "quote": "d"}]}]})
    assert q == [("other_gaps[0]", {"path": "a", "quote": "b"}), ("beyond_reference[0]", {"path": "c", "quote": "d"})]
