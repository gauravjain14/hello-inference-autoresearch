"""The orchestrator's signature on the ledger records a merge depends on: gate verdicts (with their review) and
negative-control verdicts. Readers verify it, and an unsigned or wrongly signed record is never clear.

The key is <ARC_HOME>/state/orchestrator_key (mode 0600, created by the orchestrator). Every agent and test sandbox
masks state/, and lane agents' tools deny reading it, so nothing an agent runs can sign a record.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets

from arc import ledger
from arc.ledger import _canon

UNSIGNED = ("t", "mac")  # the ledger adds `t` when it writes; `mac` is the signature itself


def _key_path():
    return ledger.ROOT / "state" / "orchestrator_key"


def key(create: bool = False) -> bytes | None:
    p = _key_path()
    if not p.exists() and create:
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as fh:
                fh.write(secrets.token_hex(32))
        except FileExistsError:
            pass
    return p.read_text().strip().encode() if p.exists() else None


def _body(rec: dict) -> str:
    return _canon({k: v for k, v in rec.items() if k not in UNSIGNED})


def sign(rec: dict) -> dict:
    """The record with the orchestrator's signature (`mac`) over every field but `t` and `mac`."""
    k = key(create=True)
    return {**rec, "mac": hmac.new(k, _body(rec).encode(), hashlib.sha256).hexdigest()}


def verify(rec: dict | None) -> bool:
    k = key()
    if not rec or not k or not isinstance(rec.get("mac"), str):
        return False
    return hmac.compare_digest(rec["mac"], hmac.new(k, _body(rec).encode(), hashlib.sha256).hexdigest())
