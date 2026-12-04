"""Jobs run a snapshot of a recorded commit, never the live tree (infra/launcher/snapshot.py): an edit made during a
launch can't reach the job, a dirty tree is refused unless a reason is given, and the process records its commit."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from infra.launcher import snapshot

REPO = Path(__file__).resolve().parents[2]


def _repo(tmp_path: Path) -> Path:
    t = tmp_path / "tree"
    (t / "infra").mkdir(parents=True)
    (t / "infra" / "__init__.py").write_text("")
    (t / "infra" / "m.py").write_text("import json, os\nprint(json.dumps({'cwd': os.getcwd(), 'snap': os.environ.get('ARC_SNAPSHOT'), "
                                      "'version': 'committed'}))\n")
    (t / "notes.txt").write_text("not in a job's paths\n")
    git = ["git", "-C", str(t), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    subprocess.run(["git", "init", "-q", str(t)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "c"], check=True)
    return t


def test_the_snapshot_is_the_commit_and_an_edit_after_it_changes_nothing(tmp_path):
    t = _repo(tmp_path)
    rec = snapshot.make(t, home=tmp_path / "snaps")
    snap = Path(rec["path"])
    assert rec["commit"] == subprocess.run(["git", "-C", str(t), "rev-parse", "HEAD"], capture_output=True,
                                           text=True).stdout.strip() and rec["dirty"] == []
    (t / "infra" / "m.py").write_text("half-edited =")  # an edit during the launch
    assert "committed" in (snap / "infra" / "m.py").read_text() and not (snap / "notes.txt").exists()
    with pytest.raises(PermissionError):
        (snap / "infra" / "m.py").write_text("x")  # read-only: nothing can edit what a job runs
    assert snapshot.make(t, reason="r", home=tmp_path / "snaps")["path"] != rec["path"]  # the edit: its own snapshot


def test_a_dirty_tree_is_refused_without_a_reason_and_copied_as_it_is_with_one(tmp_path):
    t = _repo(tmp_path)
    (t / "infra" / "new.py").write_text("x = 1\n")  # untracked code a job would import
    with pytest.raises(snapshot.DirtyTree):
        snapshot.make(t, home=tmp_path / "snaps")
    rec = snapshot.make(t, reason="a lane's uncommitted fix, measured on purpose", home=tmp_path / "snaps")
    assert rec["dirty"] == ["infra/new.py"] and "-dirty-" in rec["path"] and rec["reason"].startswith("a lane")
    assert (Path(rec["path"]) / "infra" / "new.py").read_text() == "x = 1\n"


def test_the_launcher_runs_again_from_the_snapshot_and_knows_its_commit(tmp_path):
    t = _repo(tmp_path)
    code = (f"import sys; sys.path.insert(0, {str(REPO)!r})\nfrom pathlib import Path\n"
            "from infra.launcher import snapshot\n"
            f"snapshot._home = lambda: Path({str(tmp_path / 'snaps')!r})\n"
            f"snapshot.run_from_snapshot('infra.m', [], Path({str(t)!r}))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                         env={k: v for k, v in os.environ.items() if k != snapshot.ENV})
    got = json.loads(out.stdout.strip().splitlines()[-1])
    snap = json.loads(got["snap"])["code"]
    assert got["cwd"] == snap["path"] and got["version"] == "committed" and snap["commit"] and snap["dirty"] == []


def test_the_kernel_loops_kernels_and_site_map_are_in_the_snapshot(tmp_path):
    """Stage v2 (Inkling run inkling-2-mini-h200x1-1203-233733): the site map an agent committed to arc_kernels/ was left out
    of the engine's snapshot, so the engine job mounted no arc_kernels, its tracer never ran, and the loop stopped with
    every site 'no traced shapes'."""
    t = _repo(tmp_path)
    (t / "arc_kernels").mkdir()
    (t / "arc_kernels" / "sites.json").write_text('{"inkling2_sm90_relative_attention": {}}')
    git = ["git", "-C", str(t), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "site map"], check=True)
    snap = Path(snapshot.make(t, home=tmp_path / "snaps")["path"])
    assert (snap / "arc_kernels" / "sites.json").read_text().startswith('{"inkling2')


def test_a_snapshot_made_with_other_paths_is_not_reused(tmp_path):
    """Run 233733's remeasure reused the snapshot of bb7283bd made before arc_kernels joined PATHS: the tracer stayed off.
    A snapshot whose record names other paths (or none: made before PATHS were recorded) gets a new one beside it."""
    t = _repo(tmp_path)
    (t / "arc_kernels").mkdir()
    (t / "arc_kernels" / "sites.json").write_text("{}")
    git = ["git", "-C", str(t), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "site map"], check=True)
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    old = tmp_path / "snaps" / commit  # as an older launcher left it: no arc_kernels, no paths in its record
    (old / "infra").mkdir(parents=True)
    (old / ".snapshot.json").write_text(json.dumps({"path": str(old), "commit": commit}))
    rec = snapshot.make(t, home=tmp_path / "snaps")
    assert rec["path"] != str(old) and (Path(rec["path"]) / "arc_kernels" / "sites.json").exists()
    assert (old / ".snapshot.json").exists()  # the old one is left as it is
    assert snapshot.make(t, home=tmp_path / "snaps")["path"] == rec["path"]  # and the new one is reused
