"""Bring recorded traffic from the serving volume to this computer (docs/live_loop.md, "The live loop, running").

    python -m arc.live.pull <line> --dest FOLDER [--every SECONDS]

A release writes its records into /telemetry/<line> on the Modal volume `arc-resin-telemetry` (docs/telemetry_schema.md).
One `sync` copies what is new:

- A closed file (`*.jsonl`) never changes. It is downloaded once, checked three ways (its size against the listing, its
  sha256 against one computed on the volume, its last line's record count against its own lines), and only then given
  its name. The manifest (pulled.jsonl, append-only) remembers it, so it is never downloaded again.
- A file still being written (`*.jsonl.part`) is copied again whenever it has grown. It can't be checked yet; its
  closed copy is.
- A closed file that later has another size on the volume is reported (`changed`), and the copy here stays.
- Nothing is ever deleted, here or on the volume. A file that fails its check is kept beside the good ones under a
  name no reader reads (`.rejected-<n>`), and is tried again at the next sync.

Only `requests` and `steps` are copied. Recorded prompts (`content`) are copied only with content=True.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable

VOLUME = "arc-resin-telemetry"
STREAMS = ("requests", "steps")


class Unreadable(RuntimeError):
    """The volume can't be listed or read: the caller says so and never shows an older profile instead."""


@dataclass
class Synced:
    new: list[str] = field(default_factory=list)  # closed files downloaded and checked
    open_files: list[str] = field(default_factory=list)  # files still being written, copied as they are
    bad: list[dict] = field(default_factory=list)  # {"path", "why"}: failed a check; kept aside, tried again
    changed: list[dict] = field(default_factory=list)  # closed files whose size on the volume changed later
    bytes: int = 0
    seconds: float = 0.0


class ModalStore:
    """The volume as the pull sees it: list() -> [(path, size, mtime)], read(path) -> bytes."""

    def __init__(self, volume: str = VOLUME):
        import modal
        self.vol = modal.Volume.from_name(volume)

    def list(self, folder: str) -> list[tuple[str, int, int]]:
        from modal.exception import NotFoundError
        try:
            return [(e.path, int(e.size), int(e.mtime)) for e in self.vol.listdir(folder, recursive=True)
                    if getattr(e.type, "name", str(e.type)) == "FILE"]
        except (FileNotFoundError, NotFoundError):
            return []  # nothing recorded yet

    def read(self, path: str) -> bytes:
        return b"".join(self.vol.read_file(path))


def problem(data: bytes) -> str | None:
    """Why a closed record file is not whole, or None: every line is JSON, and its footer counts its own lines."""
    lines = data.decode(errors="replace").split("\n")
    if lines[-1] != "":
        return "does not end with a newline"
    try:
        recs = [json.loads(x) for x in lines[:-1] if x.strip()]
    except ValueError:
        return "holds a line that is not JSON"
    if not recs or not isinstance(recs[0], dict) or recs[0].get("kind") != "header":
        return "has no header"
    foot = recs[-1] if isinstance(recs[-1], dict) else {}
    if foot.get("kind") != "footer":
        return "has no footer"
    if foot.get("records") != len(recs) - 2:
        return f"holds {len(recs) - 2} records but its footer says {foot.get('records')}"
    return None


class Pull:
    def __init__(self, line: str, dest: Path, store, hasher: Callable[[list[str]], dict], content: bool = False):
        if not line or "/" in line or line.startswith("."):
            raise ValueError(f"{line!r} is not the name of an engine line")
        self.line, self.dest, self.store, self.hasher = line, Path(dest), store, hasher
        self.streams = STREAMS + (("content",) if content else ())
        self.manifest = self.dest / "pulled.jsonl"
        self.done: dict[str, dict] = {}
        if self.manifest.exists():
            for ln in self.manifest.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    self.done[r["path"]] = r
        self.part_size: dict[str, int] = {}

    def _rel(self, path: str) -> str | None:
        """The path under the line's folder, when it is a record file of a stream we copy. Names from the volume are
        data: anything else is ignored."""
        parts = PurePosixPath(path.lstrip("/")).parts
        if len(parts) != 3 or parts[0] != self.line or parts[1] not in self.streams:
            return None
        name = parts[2]
        if name.startswith(".") or not name.endswith((".jsonl", ".jsonl.part")):
            return None
        return f"{parts[1]}/{name}"

    def _put(self, rel: str, data: bytes) -> None:
        to = self.dest / rel
        to.parent.mkdir(parents=True, exist_ok=True)
        tmp = to.with_name(f".{to.name}.incoming")
        tmp.write_bytes(data)
        tmp.replace(to)

    def _aside(self, rel: str, data: bytes) -> None:
        n, to = 1, self.dest / f"{rel}.rejected-1"
        while to.exists():
            n += 1
            to = self.dest / f"{rel}.rejected-{n}"
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_bytes(data)

    def sync(self) -> Synced:
        t0, out = time.time(), Synced()
        try:
            listed = self.store.list(self.line)
        except Exception as e:  # noqa: BLE001
            raise Unreadable(f"the recorded traffic of {self.line} could not be listed: {type(e).__name__}: {e}"[:300])
        got: list[tuple[str, str, int, bytes]] = []
        for path, size, _ in sorted(listed):
            rel = self._rel(path)
            if rel is None:
                continue
            if rel in self.done:
                if self.done[rel]["size"] != size:
                    out.changed.append({"path": rel, "size": size, "was": self.done[rel]["size"]})
                continue
            part = rel.endswith(".part")
            if part and (self.part_size.get(rel) == size or rel.removesuffix(".part") in self.done):
                continue
            try:
                data = self.store.read(path)
            except Exception as e:  # noqa: BLE001
                if part:  # closed (renamed) between the listing and the read: its closed copy comes next time
                    continue
                raise Unreadable(f"{path} could not be read: {type(e).__name__}: {e}"[:300])
            out.bytes += len(data)
            if part:
                self._put(rel, data)
                self.part_size[rel] = size
                out.open_files.append(rel)
            else:
                got.append((path, rel, size, data))
        remote = {}
        if got:
            try:
                remote = self.hasher([p for p, *_ in got])
            except Exception as e:  # noqa: BLE001
                raise Unreadable(f"the volume's hashes could not be computed: {type(e).__name__}: {e}"[:300])
        for path, rel, size, data in got:
            sha = hashlib.sha256(data).hexdigest()
            why = (f"{len(data)} bytes arrived, the listing says {size}" if len(data) != size else
                   f"sha256 {sha[:12]} is not the volume's {str(remote.get(path))[:12]}" if remote.get(path) != sha else
                   problem(data))
            if why:
                self._aside(rel, data)
                out.bad.append({"path": rel, "why": why})
                continue
            self._put(rel, data)
            rec = {"path": rel, "size": size, "sha256": sha, "t": round(time.time(), 3)}
            with open(self.manifest, "a") as f:
                f.write(json.dumps(rec) + "\n")
            self.done[rel] = rec
            out.new.append(rel)
        self.dest.mkdir(parents=True, exist_ok=True)
        (self.dest / "requests").mkdir(exist_ok=True)  # readable and empty: no traffic yet, not a missing folder
        out.seconds = round(time.time() - t0, 2)
        return out

    def verify(self) -> list[str]:
        """The closed files here whose bytes are no longer the ones that were checked."""
        return [p for p, r in sorted(self.done.items())
                if not (self.dest / p).exists() or hashlib.sha256((self.dest / p).read_bytes()).hexdigest() != r["sha256"]]


def for_line(line: str, dest: Path, content: bool = False) -> Pull:
    from infra.live import hash_app
    return Pull(line, dest, ModalStore(), hash_app.remote, content)


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m arc.live.pull", description=__doc__.split("\n\n")[0])
    ap.add_argument("line")
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--every", type=float, default=0.0, help="keep pulling, this many seconds apart")
    a = ap.parse_args(argv)
    p = for_line(a.line, a.dest)
    while True:
        try:
            s = p.sync()
            print(json.dumps({"t": time.strftime("%H:%M:%S"), **s.__dict__}), flush=True)
        except Unreadable as e:
            print(json.dumps({"t": time.strftime("%H:%M:%S"), "unreadable": str(e)}), flush=True)
            if not a.every:
                return 1
        if not a.every:
            return 0
        time.sleep(a.every)


if __name__ == "__main__":
    raise SystemExit(main())
