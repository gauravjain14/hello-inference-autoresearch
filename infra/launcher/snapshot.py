"""A job runs the code of a recorded commit, never a live working tree (the lead, 2026-12-03 19:30: a job that uploads
code from a tree anyone can edit mid-launch can pick up a half-edited file without failing; at 19:13 one failed with
"... was modified during build process").

At launch (job.py, infra/bench/launch.py and the other launchers' entry points), the checkout the job's code comes from,
and the engine tree it measures when that is another checkout, are snapshotted: `git archive` of HEAD, for the paths a
job imports or reads (PATHS), unpacked once per commit under <run home>/state/snapshots/<commit>/ and made read-only.
The launcher then runs again from the snapshot (same pid, os.execve), so every file Modal uploads, and every file the
driver reads, is the commit's. The result records the commit(s) under "code".

A tree with uncommitted changes in PATHS (untracked files there included) is refused, unless the job gives a reason
(params "dirty_reason"); then the snapshot is a read-only copy of the files as they are at launch, named by the commit
and a hash of the changes, and the reason is recorded with it.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

# what a job imports or reads; arc_kernels: the kernel loop's kernels and site map (stage v2), which the engine job mounts
# from its source tree (infra/launcher/resin_app.py) and its tracer needs: without it every v2 site stayed untraced
PATHS = ("arc", "infra", "engine", "bench", "docs", "arc_kernels", "pyproject.toml", "arc_engine.json")
PATHS_V1 = ("arc", "infra", "engine", "bench", "docs", "pyproject.toml", "arc_engine.json")  # a snapshot recorded no paths
SKIP = ("docs/img",)  # in a path above but neither imported nor read by a job: left out of the snapshot
ENV = "ARC_SNAPSHOT"  # set in the process that runs from a snapshot: the snapshot's record, as JSON


class DirtyTree(RuntimeError):
    pass


def _git(tree: Path, *args: str, text: bool = True):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=text, check=True).stdout


def _home() -> Path:
    from arc import ledger
    return Path(ledger.ROOT) / "state" / "snapshots"


def _paths(tree: Path, commit: str = "HEAD") -> list[str]:
    """PATHS that exist in the commit (git archive refuses a path that matches nothing), minus SKIP."""
    top = set(_git(tree, "ls-tree", "--name-only", commit).split())
    return [p for p in PATHS if p.split("/")[0] in top] + [f":(exclude){x}" for x in SKIP]


def dirty(tree: Path) -> list[str]:
    """Files under PATHS that differ from HEAD: modified, staged, deleted, or untracked (and not ignored)."""
    out = _git(tree, "status", "--porcelain", "--untracked-files=all", "--", *_paths(tree))
    return sorted({ln[3:].strip() for ln in out.splitlines() if ln.strip() and "__pycache__" not in ln})


def _read_only(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    for dirpath, dirnames, _ in os.walk(root, topdown=False):
        for name in dirnames:
            p = Path(dirpath) / name
            p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def make(tree: Path, reason: str | None = None, home: Path | None = None) -> dict:
    """The snapshot of `tree` (a git checkout): {"path", "commit", "tree", "dirty", "reason"}. Reused when it exists."""
    tree = Path(tree).resolve()
    home = Path(home or _home())
    commit = _git(tree, "rev-parse", "HEAD").strip()
    changed = dirty(tree)
    if changed and not reason:
        raise DirtyTree(f"{tree} has uncommitted changes in what a job runs ({', '.join(changed[:8])}"
                        f"{' and more' if len(changed) > 8 else ''}): commit them, or give the job a dirty_reason")
    if changed:
        h = hashlib.sha256()
        for rel in changed:
            p = tree / rel
            h.update(rel.encode() + b"\0" + (p.read_bytes() if p.is_file() else b"<deleted>"))
        name = f"{commit}-dirty-{h.hexdigest()[:12]}"
    else:
        name = commit
    dest = home / name
    rec = {"path": str(dest), "commit": commit, "tree": str(tree), "dirty": changed, "reason": reason if changed else None,
           "paths": list(PATHS)}
    if (dest / ".snapshot.json").exists():
        try:
            made = json.loads((dest / ".snapshot.json").read_text())
        except (OSError, ValueError):
            made = {}
        if made.get("paths", list(PATHS_V1)) == list(PATHS):
            return rec
        # made with other PATHS (Inkling v2, 2026-12-04: a snapshot of bb7283bd made before arc_kernels was in PATHS was
        # reused, and the tracer stayed off): a snapshot of its own beside it, never a change to the old one
        dest = home / f"{name}-p{hashlib.sha256(json.dumps(list(PATHS)).encode()).hexdigest()[:8]}"
        rec["path"] = str(dest)
        if (dest / ".snapshot.json").exists():
            return rec
    home.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=home))
    data = _git(tree, "archive", "--format=tar", commit, "--", *_paths(tree, commit), text=False)
    with tarfile.open(fileobj=__import__("io").BytesIO(data)) as tar:
        tar.extractall(tmp, filter="data")
    for rel in changed:  # a dirty tree with a reason: the files as they are now
        src, dst = tree / rel, tmp / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        elif dst.exists():
            dst.unlink()  # deleted in the tree since the commit: absent from the snapshot too
    (tmp / ".snapshot.json").write_text(json.dumps(rec, indent=1))
    _read_only(tmp)
    try:
        tmp.rename(dest)  # whole or not at all; another launcher may have made the same one meanwhile
    except OSError:
        if not (dest / ".snapshot.json").exists():
            raise
    return rec


def current() -> dict | None:
    """The snapshot record of the running process, when it runs from one."""
    raw = os.environ.get(ENV)
    return json.loads(raw) if raw else None


def run_from_snapshot(module: str, argv: list[str], root: Path, reason: str | None = None,
                      engine: Path | None = None) -> dict | None:
    """Unless this process already runs from a snapshot: snapshot `root` (and `engine`, another checkout whose engine the
    job measures), then exec `python -m module argv` from the snapshot, with the record in ARC_SNAPSHOT. Never returns
    in that case. Returns the current record when already in a snapshot."""
    if current() is not None:
        return current()
    code = make(root, reason)
    rec = {"code": code}
    env = dict(os.environ)
    if engine is not None and Path(engine).resolve() != Path(root).resolve():
        rec["engine"] = make(Path(engine), reason)
        env["ARC_RESIN_SRC"] = rec["engine"]["path"]  # the launchers that take the engine tree from the environment
    env[ENV] = json.dumps(rec)
    os.chdir(code["path"])
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, [sys.executable, "-m", module, *argv], env)
    return None  # not reached
