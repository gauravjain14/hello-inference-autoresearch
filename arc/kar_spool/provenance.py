"""Where a kar task may come from, checked before kar's driver imports any of it.

kar's driver imports a task's Python (its shapes, inputs, reference, opmodel modules) to plan and score. The rule:
the driver imports no code an agent wrote. A task folder is accepted only when
  (a) it is inside kar's own checkout ($KAR_REPO, else arc.agents.KAR_REPO) and that checkout is on a read-only mount
      (statvfs ST_RDONLY; in dev mode, inside the checkout is enough); or
  (b) the orchestrator signed it:
      - task.manifest.json lists every other regular file in the folder ({"files": [{"path", "bytes", "sha256"}]},
        sorted by path);
      - task.sig is the Ed25519 signature (hex) over the manifest's canonical JSON (arc.ledger._canon), under the
        run's verify key (runs/<run>/keys/job_verdict.pub, read-only);
      - the run's ledger stream `kar` holds a kar_task record, signed the same way, naming this folder (relative to
        the ARC home) and the manifest's sha256.
Anything else is refused, among them every folder an agent can write (a lane's clone, a kar run's workspace).

check() returns what it found. recheck() hashes the files of a signed task again: call it right before kar loads the
task, so no file is swapped between the check and the import.
"""
from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from arc.kar_spool import spool, verdict

MANIFEST, SIG = "task.manifest.json", "task.sig"


class ProvenanceError(Exception):
    """The task folder is not one kar's driver may import."""


def _files(task: Path) -> dict[str, Path]:
    """Every regular file under `task` but the manifest and the signature; a link or a special file is refused."""
    out = {}
    for dp, dirs, files in os.walk(task):
        for name in dirs + files:
            p = Path(dp) / name
            mode = os.lstat(p).st_mode
            if stat.S_ISLNK(mode):
                raise ProvenanceError(f"{p} is a link")
            if name in files and not stat.S_ISREG(mode):
                raise ProvenanceError(f"{p} is not a regular file")
        out.update({(Path(dp) / f).relative_to(task).as_posix(): Path(dp) / f for f in files})
    out.pop(MANIFEST, None)
    out.pop(SIG, None)
    return out


def manifest_of(task: Path) -> dict:
    """The manifest the orchestrator signs: every file's path, size and sha256."""
    files = _files(Path(task))
    return {"files": [{"path": rel, "bytes": files[rel].stat().st_size, "sha256": spool.sha256(files[rel].read_bytes())}
                      for rel in sorted(files)]}


def _from_kar_repo(task: Path, kar_repo: Path, dev: bool) -> dict | None:
    repo = kar_repo.resolve()
    if repo not in task.parents:
        return None
    for p in (repo, task):
        if not dev and not os.statvfs(p).f_flag & os.ST_RDONLY:
            raise ProvenanceError(f"{p} is inside kar's checkout but not on a read-only mount, so this process could "
                                  "change it")
    return {"kind": "kar_repo", "task": str(task)}


def check(task_dir, *, kar_repo, home=None, run=None, key=None, dev: bool = False) -> dict:
    """{"kind": "kar_repo" | "signed", ...} for an accepted task folder; ProvenanceError otherwise."""
    task = Path(task_dir).resolve()
    if not task.is_dir():
        raise ProvenanceError(f"{task_dir}: not a task folder")
    found = _from_kar_repo(task, Path(kar_repo), dev)
    if found:
        return found
    if not (task / MANIFEST).is_file() or not (task / SIG).is_file():
        raise ProvenanceError(f"{task}: neither inside kar's read-only checkout nor signed by the orchestrator "
                              f"({MANIFEST} and {SIG})")
    if key is None or home is None or run is None:
        raise ProvenanceError(f"{task}: a signed task needs the run's verify key and ledger to check it")
    manifest = json.loads((task / MANIFEST).read_text())
    body = spool.canonical(manifest).encode()
    from cryptography.exceptions import InvalidSignature
    try:
        key.verify(bytes.fromhex((task / SIG).read_text().strip()), body)
    except (InvalidSignature, ValueError):
        raise ProvenanceError(f"{task}: {SIG} does not verify under the run's key") from None
    rel = os.path.relpath(task, Path(home).resolve())
    digest = spool.sha256(body)
    records = spool.Spool(Path(home), run, agent="").records("kar")
    if not any(r.get("kind") == "kar_task" and r.get("task_dir") == rel and r.get("manifest_sha256") == digest
               and verdict.signed(r, key) for r in records):
        raise ProvenanceError(f"{task}: no signed kar_task record in the run's ledger names it and its manifest")
    found = {"kind": "signed", "task": str(task), "manifest": manifest}
    recheck(found)
    return found


def recheck(found: dict) -> None:
    """For a signed task: its files are exactly the manifest's, byte for byte; ProvenanceError otherwise."""
    if found["kind"] != "signed":
        return
    now = manifest_of(Path(found["task"]))
    if now != found["manifest"]:
        listed = {f["path"] for f in found["manifest"]["files"]}
        differ = sorted({f["path"] for f in now["files"]} ^ listed) or sorted(
            a["path"] for a, b in zip(now["files"], found["manifest"]["files"]) if a != b)
        raise ProvenanceError(f"{found['task']}: its files are not the signed manifest's ({', '.join(differ[:5])})")
