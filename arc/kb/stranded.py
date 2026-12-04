"""Records stranded in per-checkout stores, and how they reach the one shared store.

Before the store moved to the canonical home (arc/canonical.py), each checkout that ran with its own ARC_HOME wrote
findings to its own <home>/state/kb.jsonl. Other checkouts never saw them. This module finds those records and
appends them to the canonical store. Nothing is edited or removed: the old files stay where they are, and the
canonical store only grows.

    python -m arc.kb stranded                  # every checkout's store: shared, own (with stranded records), absent
    python -m arc.kb adopt --by <operator>     # append the stranded records to the canonical store

A record is present in the canonical store when its sha is one of the store's own, or the original sha an earlier
adopt recorded (`imported.sha`). An adopted record keeps every field it was written with, and gains
`imported: {from, home, sha, index, by, at}`. It is appended under the store's lock, chained like any other record.
- Its evidence is verified in the home it was written in, as add() verified it there.
- A record whose evidence no longer resolves is refused and stays listed.
- Lines after a break in a source store's chain are untrusted; they are listed, never adopted.
- Sample records are never adopted.
- A record is refused when the canonical store already holds a record of the same id that is as new or newer: the
  latest record of an id is the active one, so appending the older one would replace it.
"""
from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path

from arc import canonical, ledger
from arc.kb import store


def homes(extra: list[Path] | None = None) -> list[Path]:
    """Every checkout to look in: the canonical home's git worktrees (`git worktree list`), then ARC_APP_HOMES and
    `extra` (the run homes the app knows besides them)."""
    import subprocess
    base = canonical.home(ledger.ROOT)
    out = subprocess.run(["git", "-C", str(base), "worktree", "list", "--porcelain"], capture_output=True, text=True)
    found = [Path(ln[len("worktree "):]) for ln in out.stdout.splitlines() if ln.startswith("worktree ")]
    env = [Path(p) for p in os.environ.get("ARC_APP_HOMES", "").split(":") if p.strip()]
    return list(dict.fromkeys([base, *found, *env, *(extra or [])]))


def _trusted(lines: list[str]) -> tuple[list[tuple[int, dict]], dict]:
    """A store's records as (line index, row) up to the first break in its chain, and the chain's state (_walk)."""
    out, prev = [], ledger.GENESIS
    for i, ln in enumerate(lines):
        row = store._row(ln)
        if row is None or not store._chains(row, prev):
            break
        out.append((i, row))
        prev = row["sha"]
    return out, store._walk(lines)


def _present(lines: list[str]) -> set[str]:
    """The shas a store holds: its own (every trusted row, recoveries included), and the original shas of the records
    it adopted."""
    rows, st = _trusted(lines)
    return ({r["sha"] for _, r in rows}
            | {r["imported"]["sha"] for r in st["records"] if isinstance(r.get("imported"), dict)})


def _rows(path: Path) -> tuple[list[tuple[int, dict]], list[int], str | None]:
    """A store's trusted records as (line index, row), the indexes of the untrusted lines, and why the chain broke."""
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    rows, st = _trusted(lines)
    return rows, ([] if st["ok"] else list(range(len(rows), len(lines)))), st["why"]


def stranded(extra: list[Path] | None = None) -> dict:
    """Each checkout's store against the canonical one: {canonical, homes: [{home, store, kind, records, stranded:
    [{id, sha, index, t}], untrusted, why}]}. kind: canonical | shared (a link to it) | own | absent."""
    canon = store.store_path()
    have = _present([ln for ln in canon.read_text().splitlines() if ln.strip()]) if canon.exists() else set()
    out = []
    for h in homes(extra):
        p = h / "state" / "kb.jsonl"
        row = {"home": str(h), "store": str(p)}
        if not p.exists():
            out.append({**row, "kind": "absent"})
            continue
        if canon.exists() and os.path.samefile(p, canon):
            out.append({**row, "kind": "canonical" if p == canon else "shared"})
            continue
        trusted, bad, why = _rows(p)
        miss = [{"id": r["rec"].get("id"), "sha": r["sha"], "index": i, "t": r["rec"].get("t"),
                 "kind": r["rec"].get("kind")}
                for i, r in trusted if r["sha"] not in have and r["rec"].get("kind") != "recovery"]
        out.append({**row, "kind": "own", "records": len(trusted), "stranded": miss, "untrusted": bad, "why": why})
    return {"canonical": str(canon), "homes": out}


def adopt(by: str, extra: list[Path] | None = None) -> dict:
    """Append every stranded record to the canonical store (see the module docstring). Returns what was adopted, what
    was refused and why, and what was already there."""
    if not by:
        raise ValueError("adopt names who runs it")
    canon = store.store_path()
    canon.parent.mkdir(parents=True, exist_ok=True)
    adopted, refused, already = [], [], 0
    for h in stranded(extra)["homes"]:
        if h["kind"] != "own":
            continue
        home, src = Path(h["home"]), Path(h["store"])
        rows = dict(_rows(src)[0])
        for m in h["stranded"]:
            rec = rows[m["index"]]["rec"]
            f = store._from_dict(rec)
            try:
                store._check(f, root=home)
            except ValueError as e:
                refused.append({**m, "home": str(home), "why": str(e)[:400]})
                continue
            new = {**rec, "imported": {"from": str(src), "home": str(home), "sha": m["sha"], "index": m["index"],
                                       "by": by, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}}
            with open(canon, "a+") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                fh.seek(0)
                lines = store._lines(fh)
                if m["sha"] in _present(lines):  # another adopt got there first
                    already += 1
                    continue
                newer = max((str(r.get("t") or "") for r in store._walk(lines)["records"] if r.get("id") == m["id"]),
                            default="")
                if newer and newer >= str(rec.get("t") or ""):
                    # the latest record of an id is the active one: an older one appended now would replace it
                    refused.append({**m, "home": str(home), "why": f"the canonical store has a record of this id "
                                                                    f"from {newer}, not older than this one"})
                    continue
                sha = store._append(fh, lines, new)
            adopted.append({**m, "home": str(home), "new_sha": sha})
    return {"canonical": str(canon), "adopted": adopted, "refused": refused, "already": already}

