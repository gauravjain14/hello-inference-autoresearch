"""The one address clients use: it sends each session to the current release or the canary, by share.

    python -m arc.live.frontdoor serve <run> [--port 18600]      (stays up; the live loop starts it when it is not)
    python -m arc.live.frontdoor kill <run> --reason "..." [--release ID] [--by NAME]
    python -m arc.live.frontdoor resume <run> [--release ID]

It is infra/launcher/router.py with three files in runs/<run>/frontdoor/:
  routes.json   the releases and their shares; only the live loop writes it (routes())
  kill.json     the owner's kill switch; anyone here may set it, and it always wins. {"all": {...}} refuses every
                request; {"releases": {"rel-...": {...}}} takes one release out. It is read every second.
  token         what clients must send as `Authorization: Bearer ...` (made on first start, mode 0600)
Requests to the releases carry Modal credentials (arc/serving_auth.py), renewed before they end; clients never see them.
It listens on this computer only. GET /health: 200 when it can serve. GET /health/live: 200 while it runs.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from arc import env as arc_env, ledger
from infra.launcher import router as R

PY = arc_env.python_bin()
PORT = 18600


def folder(rid: str) -> Path:
    return ledger.ROOT / "runs" / rid / "frontdoor"


def _write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def _read(path: Path) -> dict:
    try:
        d = json.loads(path.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def token(rid: str) -> str:
    f = folder(rid) / "token"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, secrets.token_urlsafe(32).encode())
        os.close(fd)
    if f.stat().st_mode & 0o077:
        raise PermissionError(f"{f} is readable by others: chmod 600 it")
    return f.read_text().strip()


def routes(rid: str, ups: list[dict]) -> None:
    """What the live loop wants: [{"id", "url", "share"}]."""
    _write(folder(rid) / "routes.json", {"t": time.time(), "upstreams": ups})


def kill(rid: str, reason: str, by: str = "operator", release: str | None = None) -> None:
    """Stop traffic at once: all of it, or one release's."""
    f, rec = folder(rid) / "kill.json", {"reason": reason[:300], "by": by, "t": time.time()}
    cur = _read(f)
    if release:
        cur.setdefault("releases", {})[release] = rec
    else:
        cur["all"] = rec
    _write(f, cur)
    ledger.append(rid, "control", {"kind": "kill_switch", "release": release, "reason": reason[:300], "by": by,
                                   "summary": f"kill switch: {release or 'all traffic'} stopped by {by}: {reason}"[:400]})


def resume(rid: str, release: str | None = None, by: str = "operator") -> None:
    f = folder(rid) / "kill.json"
    cur = _read(f)
    if release:
        (cur.get("releases") or {}).pop(release, None)
    else:
        cur.pop("all", None)
    _write(f, cur)
    ledger.append(rid, "control", {"kind": "kill_switch_lifted", "release": release, "by": by,
                                   "summary": f"kill switch lifted for {release or 'all traffic'} by {by}"})


def killed(rid: str) -> dict:
    """{"all": {...} | None, "releases": {id: {...}}}. A kill file that can't be read counts as a kill of everything:
    the owner may have meant to stop the traffic."""
    f = folder(rid) / "kill.json"
    if not f.exists():
        return {"all": None, "releases": {}}
    try:
        d = json.loads(f.read_text())
        return {"all": d.get("all"), "releases": dict(d.get("releases") or {})}
    except (OSError, ValueError, AttributeError, TypeError):
        return {"all": {"reason": "kill.json could not be read"}, "releases": {}}


def stats(rid: str) -> dict | None:
    """The front door's own counts, or None when it does not answer."""
    port = _read(folder(rid) / "serving.json").get("port")
    if not port:
        return None
    req = urllib.request.Request(f"http://127.0.0.1:{port}/router/stats",
                                 headers={"Authorization": f"Bearer {token(rid)}"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)
    except (urllib.error.URLError, OSError, ValueError):
        return None


def ensure(rid: str, port: int = PORT) -> dict:
    """The running front door's stats, starting it when there is none."""
    for attempt in range(40):
        got = stats(rid)
        if got:
            return got
        if attempt == 0:
            log = open(folder(rid) / "frontdoor.log", "ab")
            subprocess.Popen([PY, "-m", "arc.live.frontdoor", "serve", rid, "--port", str(port)],
                             cwd=str(Path(__file__).resolve().parents[2]), stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True,
                             env={**os.environ, "ARC_HOME": str(ledger.ROOT), "PYTHONUNBUFFERED": "1"})
        time.sleep(0.5)
    raise RuntimeError("the front door did not start")


def apply(router: R.Router, want: dict, stop: dict) -> None:
    """Routes plus the kill switch, which always wins."""
    ups = [{**u, "off": u.get("off") is True or u["id"] in stop["releases"]} for u in want.get("upstreams") or []]
    if ups:
        router.set_routes(ups)
    router.kill(str(stop["all"].get("reason") or "killed") if stop["all"] else None)


def serve(rid: str, port: int, probe_s: float = 5.0, auth=None, once: bool = False):
    from arc.serving_auth import serving_auth
    auth = auth or serving_auth()
    d = folder(rid)
    d.mkdir(parents=True, exist_ok=True)
    while not _read(d / "routes.json").get("upstreams"):
        time.sleep(0.5)
    want = _read(d / "routes.json")
    ups = [R.Upstream(u["id"], u["url"], u.get("share", 1.0)) for u in want["upstreams"]]
    router = R.Router(ups, policy="share", upstream_headers=lambda up: auth.headers(up.url) if up.https else {},
                      down_after=3, timeout_s=900.0)
    apply(router, want, killed(rid))
    router.probe_once()
    server = R.serve(router, "127.0.0.1", port, R._tokens(str(d / "token")) if token(rid) else None,
                     str(d / "requests.jsonl"))
    _write(d / "serving.json", {"port": server.server_address[1], "pid": os.getpid(), "t": time.time()})
    print(f"[front door] 127.0.0.1:{server.server_address[1]} for {rid}; credentials: {auth.how}", flush=True)
    if once:
        return router, server
    last, seen = 0.0, ("", "")
    while True:
        want, stop = _read(d / "routes.json"), killed(rid)
        now = (json.dumps(want, sort_keys=True), json.dumps(stop, sort_keys=True))
        if now != seen and want.get("upstreams"):
            apply(router, want, stop)
            print(f"[front door {time.strftime('%H:%M:%S')}] "
                  + ", ".join(f"{u.id}={u.share:g}{' off' if u.off else ''}" for u in router.ups.values())
                  + (f"; KILLED: {router.killed}" if router.killed else ""), flush=True)
            seen = now
        if time.time() - last >= probe_s:
            router.probe_once()
            _write(d / "stats.json", {**router.stats(), "healthy": router.healthy()})
            last = time.time()
        time.sleep(1.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arc.live.frontdoor", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("run")
    s.add_argument("--port", type=int, default=PORT)
    for name in ("kill", "resume"):
        k = sub.add_parser(name)
        k.add_argument("run")
        k.add_argument("--release")
        k.add_argument("--by", default="operator")
        if name == "kill":
            k.add_argument("--reason", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        serve(a.run, a.port)
    elif a.cmd == "kill":
        kill(a.run, a.reason, a.by, a.release)
    else:
        resume(a.run, a.release, a.by)
    return 0


if __name__ == "__main__":
    sys.exit(main())
