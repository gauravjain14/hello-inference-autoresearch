"""Hold a GPU lease for a deployed release, for as long as its Modal app exists.

    python -m arc.live.holder --app arc-rel-... --label run-<rid>-serve-rel-... --gpus 1 --state FILE

A deployed release uses its GPUs whether or not the process that deployed it still runs, so that process can't own the
lease: the lease log counts a lease only while its owner lives. This process owns it. It takes the lease, says so in the
state file, and gives it back only after Modal shows the app stopped (twice in a row) and the deploy is over. A stop
signal does not end it: stopping the app does.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from arc import remote_end
from arc.gpu_lease import gpu_lease
from arc.ledger import ROOT

from arc import env as arc_env

PY = arc_env.python_bin()
POLL_S = 15.0


def _write(file: Path, **kw) -> None:
    tmp = file.with_name(file.name + ".tmp")
    tmp.write_text(json.dumps({"t": time.time(), "pid": os.getpid(), **kw}))
    tmp.replace(file)


def read(state: Path) -> dict:
    try:
        return json.loads(state.read_text())
    except (OSError, ValueError):
        return {}


def hold(app: str, label: str, gpus: int, state: Path, wait_s: float, look=remote_end.look, poll_s: float = POLL_S,
         lease=gpu_lease) -> None:
    deployed = state.with_name(state.name + ".deployed")  # the deployer writes it when its deploy command has ended
    asked = state.with_name(state.name + ".cancel")
    with lease(gpus, label, wait_s=wait_s, poll_s=3, should_stop=asked.exists):
        _write(state, state="leased", app=app, label=label)
        seen, gone, t0 = False, 0, time.time()
        while True:
            time.sleep(poll_s)
            got = look(app)
            if got is None:  # Modal did not answer: nothing is known, so nothing is given back
                gone = 0
                continue
            up = bool(got["running"])
            seen = seen or up
            over = deployed.exists() or time.time() - t0 > 2 * 3600  # a deployer that died mid-deploy
            gone = 0 if up or not over else gone + 1
            if gone >= remote_end.LOOKS:
                break
    _write(state, state="released", app=app, label=label, was_seen=seen)


def start(app: str, label: str, gpus: int, state: Path, wait_s: float) -> subprocess.Popen:
    state.parent.mkdir(parents=True, exist_ok=True)
    log = open(state.with_name(state.name + ".log"), "ab")
    return subprocess.Popen([PY, "-m", "arc.live.holder", "--app", app, "--label", label, "--gpus", str(gpus),
                             "--state", str(state), "--wait", str(wait_s)], cwd=str(Path(__file__).resolve().parents[2]),
                            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                            env={**os.environ, "ARC_HOME": str(ROOT)})


def acquire(app: str, label: str, gpus: int, state: Path, wait_s: float, sleep=time.sleep, stop=None) -> None:
    """Start a holder and return once it has the lease. Raises TimeoutError when the GPUs did not come free."""
    for suffix in (".deployed", ".cancel"):
        f = state.with_name(state.name + suffix)
        if f.exists():
            f.rename(f.with_name(f"{f.name}.{time.time():.0f}"))
    if read(state).get("state") == "leased" and remote_end.born(read(state).get("pid") or 0):
        return  # this app's holder is already there (a redeploy)
    p = start(app, label, gpus, state, wait_s)
    while read(state).get("pid") != p.pid or read(state).get("state") != "leased":
        if p.poll() is not None:
            raise TimeoutError(f"{label}: no GPU lease (the holder ended: see {state}.log)")
        if stop and stop():
            state.with_name(state.name + ".cancel").touch()
            raise InterruptedError(f"{label}: stopped while waiting for a GPU lease")
        sleep(1.0)


def deployed(state: Path) -> None:
    """The deploy command is over: from now on, Modal showing no such app means the lease can go back."""
    state.with_name(state.name + ".deployed").touch()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--app", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--wait", type=float, default=3600)
    a = ap.parse_args(argv)
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, signal.SIG_IGN)
    hold(a.app, a.label, a.gpus, a.state, a.wait)
    return 0


if __name__ == "__main__":
    sys.exit(main())
