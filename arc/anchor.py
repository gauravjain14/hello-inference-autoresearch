"""Anchored ledger heads: the orchestrator's record of what each of a run's ledger streams must contain.

The orchestrator is the only writer of a run's ledger, except for two streams other trusted processes append to
(`control`: the launcher's create/stop/resume; `acceptance`: operator acceptance requests). After every record it
writes, it notes the stream's record count, head sha and the sha256 of the whole file. A check compares the files
with that note:
  orchestrator-only streams   the file must be exactly what the orchestrator wrote (byte hash)
  control, acceptance         the file must still contain the noted prefix, and the hash chain must hold after it
Anything else (a record appended, edited or removed by another process) is tampering, and the run halts.

The note lives in two places, both outside lane agents' reach (their sandbox masks them):
  <ARC_HOME>/state/heads/<rid>.json     written after every record
  <ARC_ANCHOR_HOME>/heads/<rid>.json    committed to a local git repository at checkpoints (the root of trust)
On startup the orchestrator reads the git commit first: a state file that disagrees with it (claims a different head
for a prefix the commit covers) means state/ was rewritten. Default ARC_ANCHOR_HOME: ~/.local/share/arc/anchors.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from arc import ledger
from arc.ledger import GENESIS, row_check

FOREIGN = ("control", "acceptance")  # streams other trusted processes append to
COMMIT_EVERY_S = 30.0


def anchor_home() -> Path:
    return Path(os.environ.get("ARC_ANCHOR_HOME", str(Path.home() / ".local" / "share" / "arc" / "anchors")))


class Tampered(Exception):
    pass


def _stream_file(rid: str, stream: str) -> Path:
    return ledger.ROOT / "runs" / rid / "ledger" / f"{stream}.jsonl"


def _scan(path: Path) -> tuple[list[str], list[dict]]:
    """(lines, rows) of a stream file; a torn or unparseable line is kept as None in rows."""
    if not path.exists():
        return [], []
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    rows = []
    for ln in lines:
        try:
            rows.append(json.loads(ln))
        except ValueError:
            rows.append(None)
    return lines, rows


def _chain_ok(rows: list) -> int:
    """How many leading rows chain correctly from genesis."""
    prev = GENESIS
    for i, row in enumerate(rows):
        if not row or row_check(prev, row) is None:  # (legacy numeric-key hashes accepted, as ledger.verify does)
            return i
        prev = row["sha"]
    return len(rows)


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else hashlib.sha256(b"").hexdigest()


class Anchor:
    def __init__(self, rid: str):
        self.rid = rid
        self.heads: dict[str, dict] = {}
        self.last_commit = 0.0
        self.frozen = False  # after tampering is detected: the last good heads stay the baseline

    # ---- persistence -------------------------------------------------------------------------------------------
    def _state_file(self) -> Path:
        return ledger.ROOT / "state" / "heads" / f"{self.rid}.json"

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(anchor_home()), *args], capture_output=True, text=True, check=check)

    def committed(self) -> dict | None:
        """The heads in the anchor repository's last commit for this run, or None."""
        if not (anchor_home() / ".git").is_dir():
            return None
        p = self._git("show", f"HEAD:heads/{self.rid}.json", check=False)
        return json.loads(p.stdout) if p.returncode == 0 else None

    def save(self) -> None:
        if self.frozen:
            return
        f = self._state_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(self.heads, sort_keys=True))
        if time.time() - self.last_commit >= COMMIT_EVERY_S:
            self.commit()

    def commit(self) -> None:
        """Commit the heads to the anchor repository (one lock across every run's orchestrator)."""
        if self.frozen:
            return
        home = anchor_home()
        (home / "heads").mkdir(parents=True, exist_ok=True)
        with open(home / ".lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if not (home / ".git").is_dir():
                self._git("init", "-q")
            (home / "heads" / f"{self.rid}.json").write_text(json.dumps(self.heads, sort_keys=True, indent=1))
            self._git("add", f"heads/{self.rid}.json")
            if self._git("diff", "--cached", "--quiet", check=False).returncode:
                self._git("-c", "user.name=arc orchestrator", "-c", "user.email=orchestrator@arc.local", "commit",
                          "-q", "-m", f"{self.rid}: {sum(h['n'] for h in self.heads.values())} records")
        self.last_commit = time.time()

    # ---- the orchestrator's own writes -------------------------------------------------------------------------
    def note(self, stream: str) -> None:
        """After the orchestrator appended to `stream`: record the file as it now is."""
        if self.frozen:
            return
        _, rows = _scan(_stream_file(self.rid, stream))
        self.heads[stream] = {"n": len(rows), "head": rows[-1]["sha"] if rows and rows[-1] else None,
                              "file_sha256": _file_sha(_stream_file(self.rid, stream))}
        self.save()

    # ---- checks --------------------------------------------------------------------------------------------------
    def problems(self) -> list[str]:
        """What doesn't match the note, stream by stream (empty when the ledger is as the orchestrator left it)."""
        out = []
        on_disk = {p.stem for p in (ledger.ROOT / "runs" / self.rid / "ledger").glob("*.jsonl")}
        for stream in sorted(on_disk - set(self.heads) - set(FOREIGN)):
            out.append(f"{stream}: a stream the orchestrator never wrote")
        for stream, h in sorted(self.heads.items()):
            path = _stream_file(self.rid, stream)
            if stream not in FOREIGN:
                if _file_sha(path) != h["file_sha256"]:
                    out.append(f"{stream}: changed outside the orchestrator (expected {h['n']} records, head "
                               f"{str(h['head'])[:12]})")
                continue
            _, rows = _scan(path)
            good = _chain_ok(rows)
            if len(rows) < h["n"] or (h["n"] and (not rows[h["n"] - 1] or rows[h["n"] - 1].get("sha") != h["head"])):
                out.append(f"{stream}: the noted prefix ({h['n']} records, head {str(h['head'])[:12]}) is gone")
            elif good < len(rows):
                out.append(f"{stream}: the hash chain breaks at record {good}")
        return out

    def check(self) -> None:
        bad = self.problems()
        if bad:
            raise Tampered("; ".join(bad)[:900])

    # ---- an operator's cleared halt -----------------------------------------------------------------------------
    def current(self) -> dict[str, dict]:
        """Every stream's heads as the files are now ({n, head, file_sha256}); Tampered if any chain breaks."""
        out = {}
        for p in sorted((ledger.ROOT / "runs" / self.rid / "ledger").glob("*.jsonl")):
            _, rows = _scan(p)
            n = _chain_ok(rows)
            if n < len(rows):
                raise Tampered(f"{p.stem}: the hash chain breaks at record {n}")
            out[p.stem] = {"n": n, "head": rows[-1]["sha"] if rows else None, "file_sha256": _file_sha(p)}
        return out

    def rebase(self, heads: dict[str, dict]) -> dict:
        """Make `heads` the anchor's baseline (state/ and the anchor repository), after an operator cleared a tamper
        halt; returns the heads it replaced (the repository's last commit, else state/)."""
        try:
            before = self.committed() or json.loads(self._state_file().read_text())
        except (OSError, ValueError):
            before = {}
        self.frozen = False
        self.heads = dict(heads)
        f = self._state_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(self.heads, sort_keys=True))
        self.commit()
        return before

    # ---- startup ---------------------------------------------------------------------------------------------------
    def load(self) -> str:
        """Start from the root of trust. Returns how: 'committed' (the anchor repository's commit, checked against
        state/ and the files), or 'first use' (no commit yet: the files' valid chains are taken as they are)."""
        com = self.committed()
        try:
            st = json.loads(self._state_file().read_text())
        except (OSError, ValueError):
            st = None
        if com is None:
            for p in (ledger.ROOT / "runs" / self.rid / "ledger").glob("*.jsonl"):
                _, rows = _scan(p)
                n = _chain_ok(rows)
                if n < len(rows):
                    raise Tampered(f"{p.stem}: the hash chain breaks at record {n}")
                self.heads[p.stem] = {"n": n, "head": rows[-1]["sha"] if rows else None, "file_sha256": _file_sha(p)}
            self.commit()
            self.save()
            return "first use"
        for stream, h in com.items():  # state/ must extend the commit, never contradict it
            s = (st or {}).get(stream)
            if s is None or s["n"] < h["n"]:
                raise Tampered(f"state/heads disagrees with the anchor repository on {stream}")
            _, rows = _scan(_stream_file(self.rid, stream))
            if len(rows) < h["n"] or (h["n"] and (not rows[h["n"] - 1] or rows[h["n"] - 1].get("sha") != h["head"])):
                raise Tampered(f"{stream}: the committed prefix ({h['n']} records) is gone")
            if _chain_ok(rows) < len(rows):
                raise Tampered(f"{stream}: the hash chain is broken")
        self.heads = st
        for stream, h in self.heads.items():  # records written after the last commit must still chain
            _, rows = _scan(_stream_file(self.rid, stream))
            if len(rows) < h["n"] or (h["n"] and (not rows[h["n"] - 1] or rows[h["n"] - 1].get("sha") != h["head"])):
                raise Tampered(f"{stream}: state/heads names a head the file doesn't have")
            # the one record an orchestrator can write and then die before noting it: accepted, nothing more
            if stream not in FOREIGN and len(rows) == h["n"] + 1 and _chain_ok(rows) == len(rows):
                self.note(stream)
        self.check()
        self.commit()
        return "committed"
