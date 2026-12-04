"""Append-only, hash-chained evidence ledger. Every measurement, decision and engine change lands here.

Each stream is one JSONL file under runs/<run>/ledger/<stream>.jsonl. Its records are
{"rec": {...}, "prev": <sha of the previous line>, "sha": sha256(prev + canonical(rec))}.
`verify(run)` re-walks every chain. Editing or dropping any earlier line breaks it.
"""
from __future__ import annotations

import contextvars
import fcntl
import hashlib
import json
import time
from pathlib import Path

import os
_HERE = Path(__file__).resolve().parents[1]
_CANON_HOME = _HERE.parents[2] if _HERE.parent.name == "snapshots" and _HERE.parents[1].name == "state" else _HERE
# One canonical home for every worktree and snapshot, so all lanes share one ledger and one GPU lease log.
ROOT = Path(os.environ.get("ARC_HOME", str(_CANON_HOME)))
GENESIS = "0" * 64


def _canon(rec: dict) -> str:
    """The bytes a record is hashed and signed over: its JSON form, keys sorted. It goes through JSON first, so a dict
    with integer keys hashes as it reads back (string keys, sorted as strings); for any record that is already plain
    JSON this is the same text as before."""
    return json.dumps(json.loads(json.dumps(rec, default=str)), sort_keys=True, separators=(",", ":"), default=str)


def _intkeys(o):
    """A record as it was before it was written, when it had integer keys: digit-string keys back to integers."""
    if isinstance(o, dict):
        return {(int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k): _intkeys(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_intkeys(v) for v in o]
    return o


def _legacy_canon(rec: dict) -> str | None:
    """How records were hashed before 2026-12-02: without the JSON pass, so integer keys sorted as numbers."""
    try:
        return json.dumps(_intkeys(rec), sort_keys=True, separators=(",", ":"), default=str)
    except TypeError:  # integer and string keys mixed in one dict: never written that way
        return None


def _path(run: str, stream: str, root: Path | None = None) -> Path:
    p = (root or ROOT) / "runs" / run / "ledger" / f"{stream}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# Who a record is from, when a request writes it: a signed-in member, or {"legacy": by} for the operator token and an
# owner's name before accounts are on (arc/accounts.py sets it for the request's duration). A signed record ("mac" or
# "sig") gets none added here: its signer decides whether the signature covers it.
ACTOR: contextvars.ContextVar = contextvars.ContextVar("arc_actor", default=None)


def append(run: str, stream: str, rec: dict, root: Path | None = None) -> str:
    actor = ACTOR.get()
    add = actor and "actor" not in rec and "mac" not in rec and "sig" not in rec
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **rec, **({"actor": actor} if add else {})}
    path = _path(run, stream, root)
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]
        prev = json.loads(lines[-1])["sha"] if lines else GENESIS
        sha = hashlib.sha256((prev + _canon(rec)).encode()).hexdigest()
        fh.write(json.dumps({"rec": rec, "prev": prev, "sha": sha}, default=str) + "\n")
    return sha


def read(run: str, stream: str, root: Path | None = None) -> list[dict]:
    path = _path(run, stream, root)
    if not path.exists():
        return []
    return [json.loads(ln)["rec"] for ln in path.read_text().splitlines() if ln.strip()]


def row_check(prev: str, row: dict) -> str | None:
    """How a ledger line checks against the line before it: "ok", "numeric_keys" (a record written before
    2026-12-02 that matches only as hashed with its integer keys), or None (it does not)."""
    if not isinstance(row, dict) or row.get("prev") != prev:
        return None
    if row.get("sha") == hashlib.sha256((prev + _canon(row.get("rec"))).encode()).hexdigest():
        return "ok"
    old = _legacy_canon(row.get("rec"))
    if old is not None and row.get("sha") == hashlib.sha256((prev + old).encode()).hexdigest():
        return "numeric_keys"
    return None


def verify(run: str) -> dict:
    """Every stream's chain: {"ok", "records"}, plus "numeric_keys" (line numbers) and a "note" when a record written
    before 2026-12-02 matched only as hashed with its integer keys (the old hashing; not a change to the record)."""
    out = {}
    for path in sorted((ROOT / "runs" / run / "ledger").glob("*.jsonl")):
        prev, ok, n, legacy = GENESIS, True, 0, []
        for ln in path.read_text().splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            n += 1
            how = row_check(prev, row)
            if how is None:
                ok = False
                break
            if how == "numeric_keys":
                legacy.append(n)
            prev = row["sha"]
        out[path.stem] = {"ok": ok, "records": n}
        if legacy:
            out[path.stem].update(numeric_keys=legacy, note=f"line{'s' if len(legacy) > 1 else ''} "
                                  f"{', '.join(map(str, legacy))} hashed with numeric keys (written before the ledger "
                                  "normalised keys); the chain links and hashes check")
    return out
