"""kar's request queue, split between the driver and its agents (docs/launcher.md, "Nested views").

kar's own server (kar/run/server.py) reads requests from, and writes answers to, one folder, ws/queue, that every agent
can write. So an agent could write the answer to another agent's request, or a heartbeat for a driver that is gone.
In the sandbox split each kar agent runs in a narrower view (arc/sandbox_nest.py --kar-agent) where only its own inbox
is writable:

    ws/queue/in/<lane>/<rid>.req.json    a lane's requests ({"argv": [...], "cwd": ...}); only that lane writes here
    ws/queue/in/<lane>/last              the lane's last request id, for the client's `wait`
    ws/queue/out/<rid>.res.json          the answers ({"id", "out", "code", "s"}), written by the driver only
    ws/queue/out/server.json             the driver's heartbeat ({"pid", "t"})

A request's lane is the inbox it is in, never a field in it, and its id must start with "<lane>-", so a lane cannot make
the driver answer under another lane's id. serve() replaces kar.run.server.serve in the driver (install.py), and
executes each request with kar's own kar.run.commands.execute, as kar's server does. The agents' side is client.py.
"""
from __future__ import annotations

import json
import os
import re
import stat
import threading
import time
from pathlib import Path

LANE = re.compile(r"[A-Za-z0-9]{1,16}")
RID = re.compile(r"[A-Za-z0-9._-]{1,96}")
MAX_REQUEST_BYTES = 64 * 1024
MAX_THREADS = 64
FRESH_S = 15          # a heartbeat older than this means no driver is serving (kar's client uses the same)


def folders(ws) -> tuple[Path, Path]:
    """(the inboxes' folder, the answers' folder) of a run's workspace."""
    q = Path(ws) / "queue"
    return q / "in", q / "out"


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def _read_request(path: Path) -> dict | None:
    """A request file, opened without following a link and read up to MAX_REQUEST_BYTES; None if it is not one."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            return None
        data = f.read(MAX_REQUEST_BYTES + 1)
    try:
        req = json.loads(data) if len(data) <= MAX_REQUEST_BYTES else None
    except ValueError:
        return None
    ok = isinstance(req, dict) and isinstance(req.get("argv"), list) and all(isinstance(a, str) for a in req["argv"])
    return req if ok else None


def _requests(qin: Path):
    """(lane, request id, path) of every waiting request, oldest first within a lane. Inboxes are folders named like
    a lane; a request id that does not start with its lane's name is set aside as .refused."""
    for lane_dir in sorted(qin.iterdir()) if qin.is_dir() else []:
        if not LANE.fullmatch(lane_dir.name) or not stat.S_ISDIR(os.lstat(lane_dir).st_mode):
            continue
        paths = []
        for p in lane_dir.glob("*.req.json"):
            try:
                paths.append((os.lstat(p).st_mtime, p))
            except OSError:
                continue
        for _, p in sorted(paths):
            rid = p.name[:-len(".req.json")]
            if RID.fullmatch(rid) and rid.startswith(lane_dir.name + "-"):
                yield lane_dir.name, rid, p
            else:
                try:
                    os.replace(p, p.with_name(p.name[:-len(".req.json")] + ".refused"))
                except OSError:
                    pass


def serve(root, stop=None, log=None):
    """Execute the agents' requests from the split queue until `stop` is set (kar.run.server.serve's contract)."""
    from kar.run.commands import execute
    ws = os.path.realpath(os.path.join(root, "ws"))
    qin, qout = folders(ws)
    qin.mkdir(parents=True, exist_ok=True)
    qout.mkdir(parents=True, exist_ok=True)
    stop = stop or threading.Event()
    live: list[threading.Thread] = []

    def beat():
        while not stop.is_set():
            _write_json(qout / "server.json", {"pid": os.getpid(), "t": time.time()})
            stop.wait(2.0)

    def handle(taken: Path, rid: str, lane: str, req: dict):
        cwd = req.get("cwd") if isinstance(req.get("cwd"), str) else ws
        if not os.path.realpath(cwd).startswith(ws + os.sep) and os.path.realpath(cwd) != ws:
            cwd = ws
        t0 = time.time()
        try:
            out, code = execute(root, req["argv"], cwd=cwd, lane=lane)
        except BaseException as e:  # noqa: BLE001 - the driver must answer every request, even a SystemExit
            out, code = f"harness error: {type(e).__name__}: {e}", 4
        _write_json(qout / f"{rid}.res.json", {"id": rid, "out": out, "code": code, "s": round(time.time() - t0, 1)})
        try:
            os.replace(taken, taken.with_name(rid + ".done.json"))
        except OSError:
            pass

    for stale in qin.glob("*/*.run.json"):           # taken by a driver that died: their clients are gone too
        os.replace(stale, stale.with_name(stale.name[:-len(".run.json")] + ".stale.json"))
    threading.Thread(target=beat, daemon=True).start()
    try:
        while not stop.is_set():
            live[:] = [t for t in live if t.is_alive()]
            for lane, rid, p in _requests(qin):
                if len(live) >= MAX_THREADS:
                    break
                req = _read_request(p)
                taken = p.with_name(rid + ".run.json")
                try:
                    os.replace(p, taken)
                except OSError:
                    continue
                if req is None:
                    _write_json(qout / f"{rid}.res.json", {"id": rid, "out": "not a request", "code": 2, "s": 0})
                    continue
                if log:
                    log(f"[serve] {lane} {rid}: ./kar {' '.join(req['argv'])}")
                t = threading.Thread(target=handle, args=(taken, rid, lane, req), daemon=True)
                t.start()
                live.append(t)
            stop.wait(0.3)
        for t in live:
            t.join(timeout=5)
    finally:
        stop.set()
        _write_json(qout / "server.json", {"pid": os.getpid(), "t": 0})   # stale at once: the driver is gone
