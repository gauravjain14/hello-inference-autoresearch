"""Checking the orchestrator's job_verdict before kar uses anything a job returned.

Inside the lane's sandbox the spool folder is writable, by the driver and by every agent kar starts next to it, so a
request line or a staged input could change after the driver wrote it. A verdict counts only when
  1. its Ed25519 signature (`sig`, hex, over the ledger's canonical JSON of every field but `t`, `mac` and `sig`)
     verifies under the orchestrator's public key, which must be on a read-only mount;
  2. it names this request and agent, the hash of the request's arguments as the driver sent them
     (`request_sha256`), and the hash of the inputs as the driver staged them (`inputs_sha256`);
and a returned file is used only if its bytes match the verdict's output manifest (the results folder is read-only
in the sandbox; the check costs one hash of bytes read anyway).

The orchestrator's HMAC (`mac`, arc/signing.py) cannot be checked here: its key is never mounted in the sandbox, and
holding it would let the sandbox forge verdicts.
"""
from __future__ import annotations

import os
from pathlib import Path

from arc.kar_spool import spool

UNSIGNED = ("t", "mac", "sig")


class VerdictError(Exception):
    """A verdict or a returned file failed a check; nothing from the job is used."""


def body(rec: dict) -> bytes:
    """The signed bytes of a record."""
    return spool.canonical({k: v for k, v in rec.items() if k not in UNSIGNED}).encode()


def load_key(path: Path, dev: bool = False):
    """The orchestrator's Ed25519 public key (64 hex characters in a file). Whoever can write the file or its folder
    can swap the key and make any verdict verify, so both must be on a read-only mount, as the sandbox mounts the
    run's keys/ folder. A permission bit is not enough: this process's uid could change it back. In dev mode
    (mode.py), not writable by this process is enough."""
    path = Path(path)
    if not path.is_file():
        raise VerdictError(f"no verdict key at {path}")
    for p in (path, path.parent):
        if dev and os.access(p, os.W_OK):
            raise VerdictError(f"{p} is writable from this process, so the verdict key could be replaced")
        if not dev and not os.statvfs(p).f_flag & os.ST_RDONLY:
            raise VerdictError(f"{p} is not on a read-only mount, so this process could replace the verdict key "
                               "(the sandbox mounts the run's keys/ folder read-only)")
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        raise VerdictError("checking job verdicts needs the `cryptography` package") from None
    try:
        return Ed25519PublicKey.from_public_bytes(bytes.fromhex(path.read_text().strip()))
    except ValueError as e:
        raise VerdictError(f"{path}: not an Ed25519 public key in hex ({e})") from None


def signed(rec: dict, key) -> bool:
    """Whether the orchestrator signed `rec`."""
    from cryptography.exceptions import InvalidSignature
    try:
        key.verify(bytes.fromhex(rec.get("sig") or ""), body(rec))
    except (InvalidSignature, ValueError, TypeError):
        return False
    return True


def check(rec: dict, key, *, request: str, agent: str, request_sha256: str, inputs_sha256: str) -> None:
    """Raise VerdictError unless `rec` is the orchestrator's signed verdict on exactly this request."""
    if not signed(rec, key):
        raise VerdictError(f"the verdict on {request} has no valid signature")
    for field, want in (("request", request), ("agent", agent), ("request_sha256", request_sha256),
                        ("inputs_sha256", inputs_sha256)):
        if rec.get(field) != want:
            raise VerdictError(f"the verdict on {request} has {field} {rec.get(field)!r}, expected {want!r}")


def output(rec: dict, results: Path, path: str) -> bytes | None:
    """The bytes of returned file `path` (relative to the job's workdir), checked against the verdict's manifest, or
    None when the verdict lists no such file. Raises VerdictError when the file is missing or differs. (A verdict
    lists its first 200 outputs; the backend's jobs return one file each.)"""
    entry = next((o for o in rec.get("outputs") or [] if o.get("path") == path), None)
    if entry is None:
        return None
    try:
        data = (results / "outputs" / path).read_bytes()
    except OSError as e:
        raise VerdictError(f"{path}: listed in the verdict but unreadable ({e})") from None
    if len(data) != entry.get("bytes") or spool.sha256(data) != entry.get("sha256"):
        raise VerdictError(f"{path}: its bytes do not match the verdict's manifest")
    return data
