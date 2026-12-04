"""Narrower views inside a lane sandbox (docs/launcher.md, "Nested views: kar's driver and its agents").

A lane sandbox (arc/sandbox.py) holds processes that should not trust one another: kar's driver checks a GPU job's
verified results and scores candidates from them, while kar's own coding agents are the ones being scored. They
share a uid, so the boundary is the mount view: this launcher starts a command in a nested bubblewrap view of the
current one where everything is read-only except what is named, and named paths can be hidden (an empty, read-only
folder in their place). It can only narrow a view, never widen it: a path writable here must already be writable in
the view it is started from.

    python -I arc/sandbox_nest.py [--rw P]... [--ro P]... [--hide P]... [--chdir D] -- CMD...
    python -I arc/sandbox_nest.py --kar-driver RUN [--rw P]... -- CMD...
    python -I arc/sandbox_nest.py --kar-agent RUN LANE [--home H] -- CMD...

The view: the current root read-only; a fresh /dev, /proc (own PID namespace) and /tmp; the --ro paths bound again
read-only and the --rw paths writable (so they stay visible under the fresh /tmp); --hide paths replaced by an empty
read-only folder. The network namespace is the lane's own (loopback only, the model-API shim), and the model socket
stays reachable. The environment is inherited.

kar's layout (lane K, kar 0.3.0) and the two views:
  driver   RUN writable (state, ledger, candidates, gpu/, evidence/, milestones/, agents/, ws/) plus what the caller
           names (the agent's spool, to send job requests); everything else read-only, results included.
  agent    RUN/ws read-only, except its own lane folder RUN/ws/lanes/LANE and its request inbox RUN/ws/queue/in/LANE;
           responses (RUN/ws/queue/out) read-only; RUN outside ws hidden (the verified results in gpu/, candidates,
           ledger, state); its HOME writable (with .claude/settings.json read-only, if present). The spool and the
           results stay read-only, so kar's in-process fallback (a stale driver heartbeat) fails closed.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

RESERVED = ("/", "/proc", "/dev", "/tmp", "/usr", "/etc", "/bin", "/lib", "/lib64", "/sbin", "/run")


def _path(p: str, what: str) -> str:
    q = os.path.realpath(p)
    if q in RESERVED or not os.path.isabs(p):
        raise SystemExit(f"sandbox_nest: {what} {p!r} is not a path this launcher binds")
    return q


def build(rw: list[str], ro: list[str], hide: list[str], chdir: str, cmd: list[str],
          protect: list[str] | None = None) -> list[str]:
    """The nested bwrap command line. The current root is bound read-only and /dev, /proc and /tmp are fresh; then
    the named paths are applied parent first (shorter paths first; at one path: hide, read-only, writable, protect),
    so a rule on a path inside another always wins; hidden folders are made read-only last, once everything bound
    beneath them is in place. `protect` paths are bound read-only again after everything else (a settings file
    inside a writable HOME)."""
    rw = [_path(p, "--rw") for p in rw]
    ro = [_path(p, "--ro") for p in ro]
    hide = [_path(p, "--hide") for p in hide]
    protect = [_path(p, "protect") for p in protect or []]
    for p in rw:
        if not os.path.isdir(p) and not os.path.isfile(p):
            raise SystemExit(f"sandbox_nest: --rw {p} does not exist")
    # through arc/sandbox_exec.py: the agent can't make user namespaces of its own (no `unshare -Urm`, no bwrap)
    argv = [sys.executable, "-I", str(Path(__file__).resolve().parent / "sandbox_exec.py"), "--ro-bind", "/", "/",
            "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--unshare-pid", "--unshare-ipc",
            "--die-with-parent", "--new-session"]
    ops = [(len(p), 0, "hide", p) for p in hide] + [(len(p), 1, "ro", p) for p in ro if os.path.exists(p)] + \
        [(len(p), 2, "rw", p) for p in rw] + [(len(p), 3, "protect", p) for p in protect if os.path.exists(p)]
    for _, _, op, p in sorted(ops):
        argv += ["--tmpfs", p] if op == "hide" else ["--bind", p, p] if op == "rw" else ["--ro-bind", p, p]
    for p in hide:
        argv += ["--remount-ro", p]
    return argv + ["--chdir", _path(chdir, "--chdir"), *cmd]


def kar_driver(run: str, extra_rw: list[str]) -> dict:
    """kar's driver: its run folder writable (plus what the caller names, such as the agent's spool)."""
    return {"rw": [run, *extra_rw], "ro": [], "hide": [], "protect": [], "chdir": run}


def kar_agent(run: str, lane: str, home: str | None) -> dict:
    """One kar coding agent: its lane folder, its request inbox and its HOME writable; the rest of ws read-only; the
    run folder outside ws hidden (state, ledger, candidates, the verified results in gpu/, evidence, agents/)."""
    if not lane or "/" in lane or lane in (".", "..") or not lane.isprintable():
        raise SystemExit(f"sandbox_nest: lane {lane!r} is not a lane name")
    ws = Path(run) / "ws"
    rw = [str(ws / "lanes" / lane), str(ws / "queue" / "in" / lane)]
    for p in rw:
        Path(p).mkdir(parents=True, exist_ok=True)
    protect = []
    if home:
        Path(home).mkdir(parents=True, exist_ok=True)
        rw.append(home)
        protect.append(str(Path(home) / ".claude" / "settings.json"))  # the agent can't rewrite its own permissions
    return {"rw": rw, "ro": [str(ws)], "hide": [run], "protect": protect, "chdir": str(ws)}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: sandbox_nest.py [options] -- CMD...")
    i = argv.index("--")
    opts, cmd = argv[:i], argv[i + 1:]
    if not cmd:
        raise SystemExit("sandbox_nest: no command")
    ap = argparse.ArgumentParser(prog="sandbox_nest")
    ap.add_argument("--rw", action="append", default=[])
    ap.add_argument("--ro", action="append", default=[])
    ap.add_argument("--hide", action="append", default=[])
    ap.add_argument("--chdir")
    ap.add_argument("--kar-driver", metavar="RUN")
    ap.add_argument("--kar-agent", nargs=2, metavar=("RUN", "LANE"))
    ap.add_argument("--home")
    a = ap.parse_args(opts)
    if a.kar_agent:
        v = kar_agent(a.kar_agent[0], a.kar_agent[1], a.home)
    elif a.kar_driver:
        v = kar_driver(a.kar_driver, a.rw)
    else:
        v = {"rw": a.rw, "ro": [], "hide": [], "protect": [], "chdir": a.chdir or os.getcwd()}
    v["ro"] += a.ro
    v["hide"] += a.hide
    full = build(v["rw"], v["ro"], v["hide"], v["chdir"], cmd, v["protect"])
    os.execvp(full[0], full)
    return 0


if __name__ == "__main__":
    sys.exit(main())
