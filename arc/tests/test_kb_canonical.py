"""One knowledge base for every checkout (arc/canonical.py, arc/kb/stranded.py).

Every test builds its own git repository in the temp folder, with a main worktree and worktrees of it, so nothing here
touches the real canonical home.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from arc import canonical, gpu_lease, kb, ledger, spend
from arc.kb import store, stranded


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args], cwd=cwd, check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A main worktree and three worktrees of it (a, b, c), each with the doc a test finding cites."""
    main = tmp_path / "main"
    main.mkdir()
    _git(main, "init", "-q")
    (main / "README").write_text("x\n")
    _git(main, "add", "README")
    _git(main, "commit", "-qm", "init")
    wts = {}
    for name in ("a", "b", "c"):
        _git(main, "worktree", "add", "-q", "-b", f"lane-{name}", str(tmp_path / f"wt-{name}"))
        wts[name] = tmp_path / f"wt-{name}"
    for h in (main, *wts.values()):
        (h / "docs").mkdir(exist_ok=True)
        (h / "docs" / "note.md").write_text("measured: 3.2 ms\n")
    monkeypatch.delenv(canonical.ENV, raising=False)
    monkeypatch.delenv("ARC_APP_HOMES", raising=False)
    monkeypatch.setattr(canonical, "_cache", {})
    return {"main": main, **wts}


def _finding(fid: str = "t/one", **kw) -> kb.Finding:
    base = dict(id=fid, claim="a measured thing", kind="measurement", scope={"hardware": "H200"},
                evidence=[{"kind": "doc", "path": "docs/note.md", "quote": "3.2 ms"}], date="2026-12-03",
                confidence="medium", measured_by="test")
    return kb.Finding(**{**base, **kw})


def test_a_worktree_resolves_to_the_main_worktree(repo, tmp_path, monkeypatch):
    main = repo["main"].resolve()
    assert canonical.home(repo["a"]).resolve() == main
    assert canonical.home(repo["main"]).resolve() == main
    plain = tmp_path / "plain"
    plain.mkdir()
    assert canonical.home(plain) == plain  # not a git checkout: its own home
    assert canonical.state("kb.jsonl", repo["b"]).resolve() == main / "state" / "kb.jsonl"
    with pytest.raises(ValueError, match="not shared state"):
        canonical.state("orchestrator_key", repo["a"])  # keys stay with their home
    monkeypatch.setenv(canonical.ENV, str(tmp_path / "elsewhere"))
    assert canonical.home(repo["a"]) == tmp_path / "elsewhere"


def test_a_home_under_the_temp_folder_never_resolves_outside_it(tmp_path, monkeypatch):
    monkeypatch.delenv(canonical.ENV, raising=False)
    monkeypatch.setattr(canonical, "_cache", {})
    monkeypatch.setattr(canonical, "_main_worktree", lambda root: Path("/home/someone/real-checkout"))
    assert canonical.home(tmp_path) == tmp_path


def test_a_finding_written_from_one_worktree_is_seen_by_a_run_in_another(repo, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", repo["a"])
    sha = kb.add(_finding())
    assert (repo["main"] / "state" / "kb.jsonl").exists()
    assert not (repo["a"] / "state" / "kb.jsonl").exists()  # never a per-checkout copy
    monkeypatch.setattr(ledger, "ROOT", repo["b"])
    assert "t/one" in {f.id for f in kb.load()}
    assert [f.id for f in kb.query(hardware="H200") if f.id == "t/one"] == ["t/one"]
    assert store.chain()["records"][-1]["id"] == "t/one" and len(sha) == 64


def test_the_operator_settings_and_other_shared_state_come_from_the_canonical_home(repo, monkeypatch):
    (repo["main"] / "state").mkdir()
    (repo["main"] / "state" / "operator.json").write_text(json.dumps({"kb": {"deny": ["secretdir"]}}))
    monkeypatch.setattr(ledger, "ROOT", repo["a"])
    assert kb.settings()["deny"] == ["secretdir"]
    for name in canonical.SHARED:
        assert canonical.state(name, repo["c"]).resolve() == (repo["main"] / "state" / name).resolve()
    # the modules that hold shared state resolve it the same way from their own home
    assert gpu_lease.LOG == canonical.state("gpu_leases.jsonl", gpu_lease.ROOT)
    assert gpu_lease.OPERATOR == canonical.state("operator.json", gpu_lease.ROOT)
    assert spend.CACHE == canonical.state("billing_cache.json", gpu_lease.ROOT)


def _own_store(home: Path, *recs: dict) -> list[str]:
    """Write records into a checkout's own (old-style) store, chained; return their shas."""
    p = home / "state" / "kb.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    shas = []
    for rec in recs:
        with open(p, "a+") as fh:
            fh.seek(0)
            shas.append(store._append(fh, store._lines(fh), rec))
    return shas


def _rec(f: kb.Finding, t: str) -> dict:
    from dataclasses import asdict
    return {"t": t, **asdict(f)}


def test_stranded_records_are_listed_then_adopted_once_with_their_provenance(repo, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", repo["a"])
    kb.add(_finding("t/newer"))  # canonical already holds t/newer, written now
    (repo["b"] / "state").mkdir()
    os.symlink(repo["main"] / "state" / "kb.jsonl", repo["b"] / "state" / "kb.jsonl")  # linked by hand: shared
    good = _rec(_finding("t/stranded"), "2026-12-03T12:00:00-0800")
    broken = _rec(_finding("t/no-evidence", evidence=[{"kind": "doc", "path": "docs/gone.md"}]),
                  "2026-12-03T12:01:00-0800")
    older = _rec(_finding("t/newer", claim="the older claim"), "2026-12-01T00:00:00-0800")
    shas = _own_store(repo["c"], good, broken, older)

    st = {h["home"]: h for h in stranded.stranded()["homes"]}
    assert st[str(repo["b"])]["kind"] == "shared"
    own = st[str(repo["c"])]
    assert own["kind"] == "own" and [m["sha"] for m in own["stranded"]] == shas

    res = stranded.adopt("test")
    assert [m["id"] for m in res["adopted"]] == ["t/stranded"]
    assert {m["id"]: m["why"] for m in res["refused"]}.keys() == {"t/no-evidence", "t/newer"}
    rec = store.chain()["records"][-1]
    assert rec["id"] == "t/stranded" and rec["t"] == good["t"]  # written as it was, with where it came from
    assert rec["imported"]["sha"] == shas[0] and rec["imported"]["home"] == str(repo["c"])
    assert rec["imported"]["by"] == "test"
    assert store.chain()["ok"]
    monkeypatch.setattr(ledger, "ROOT", repo["b"])  # a run in another checkout sees it
    assert "t/stranded" in {f.id for f in kb.load()}
    # the active t/newer is the canonical one, not the older stranded copy
    assert next(f for f in kb.load() if f.id == "t/newer").claim == "a measured thing"

    again = stranded.adopt("test")
    assert again["adopted"] == [] and len(again["refused"]) == 2  # idempotent: the adopted one is present by sha
    left = {h["home"]: h for h in stranded.stranded()["homes"]}[str(repo["c"])]["stranded"]
    assert [m["id"] for m in left] == ["t/no-evidence", "t/newer"]
    assert (repo["c"] / "state" / "kb.jsonl").read_text().count("\n") == 3  # the old store is left as it was
