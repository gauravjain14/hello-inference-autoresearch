"""One shared runner for chains of steps (the lead, 2026-12-03 evening): hand-written shell logged `date`'s exit status
as the job's ("echo ... rc $?" after "$(date)") in two lanes, and edits in a developer's checkout blocked queued jobs
twice. Each step's true exit code and duration are logged, a chain stops at the first failure, and a step refuses to
start from a checkout with uncommitted changes in what jobs run (infra/launcher/snapshot.py's paths) unless --dirty-ok
says why.

    python -m arc.steps run   --log L [--name N] [--cwd DIR] [--dirty-ok REASON] -- <command ...>
    python -m arc.steps chain --log L [--cwd DIR] [--dirty-ok REASON] [--keep-going] \\
        --step "T-1A=python -m infra.launcher.saved_job ..." --step "T-1C=..."

Each log line: "<time> step <name> start|end rc=<code> s=<seconds>|refused why=<...>", plus the command's own output.
Exit status: the failed step's code (or 0), 2 when a step was refused.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
from pathlib import Path

REFUSED = 2


def _stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def dirty(cwd: Path) -> list[str]:
    """Uncommitted changes in what jobs run, in the checkout `cwd` belongs to ([] outside a git checkout)."""
    top = subprocess.run(["git", "-C", str(cwd), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if top.returncode:
        return []
    from infra.launcher import snapshot
    return snapshot.dirty(Path(top.stdout.strip()))


def run(cmd: list[str], log: Path, name: str | None = None, cwd: Path | None = None, dirty_ok: str | None = None) -> int:
    """Run one step, its output appended to `log`; returns its exit code (REFUSED when the checkout is dirty)."""
    cwd = Path(cwd or ".").resolve()
    name = name or Path(cmd[0]).name
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        changed = dirty(cwd)
        if changed and not dirty_ok:
            fh.write(f"{_stamp()} step {name} refused why=uncommitted changes in {cwd} ({', '.join(changed[:8])}); commit "
                     f"them, or --dirty-ok with a reason\n")
            return REFUSED
        fh.write(f"{_stamp()} step {name} start cwd={cwd} cmd={shlex.join(cmd)}"
                 + (f" dirty_ok={dirty_ok!r} changed={changed[:8]}" if changed else "") + "\n")
        fh.flush()
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT).returncode
        fh.write(f"{_stamp()} step {name} end rc={rc} s={time.time() - t0:.1f}\n")
    return rc


def chain(steps: list[tuple[str, list[str]]], log: Path, cwd: Path | None = None, dirty_ok: str | None = None,
          keep_going: bool = False) -> int:
    """Run steps in order; stop at the first that fails (unless keep_going). Returns the first failure's code, or 0."""
    first = 0
    for name, cmd in steps:
        rc = run(cmd, log, name, cwd, dirty_ok)
        if rc and not first:
            first = rc
        if rc and not keep_going:
            with open(log, "a") as fh:
                fh.write(f"{_stamp()} chain stopped after {name} (rc={rc}); not run: "
                         f"{', '.join(n for n, _ in steps[[s[0] for s in steps].index(name) + 1:]) or 'none'}\n")
            return rc
    return first


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="python -m arc.steps")
    sub = ap.add_subparsers(dest="what", required=True)
    for w in ("run", "chain"):
        s = sub.add_parser(w)
        s.add_argument("--log", type=Path, required=True)
        s.add_argument("--cwd", type=Path, default=None)
        s.add_argument("--dirty-ok", default=None, help="run from a checkout with uncommitted changes, and why")
        if w == "run":
            s.add_argument("--name", default=None)
        else:
            s.add_argument("--step", action="append", default=[], help="NAME=command (split as a shell would, not run by one)")
            s.add_argument("--keep-going", action="store_true")
    a = ap.parse_args(argv)
    if a.what == "run":
        if not cmd:
            ap.error("run needs a command after --")
        return run(cmd, a.log, a.name, a.cwd, a.dirty_ok)
    steps = [(s.split("=", 1)[0], shlex.split(s.split("=", 1)[1])) for s in a.step]
    if not steps:
        ap.error("chain needs at least one --step NAME=command")
    return chain(steps, a.log, a.cwd, a.dirty_ok, a.keep_going)


if __name__ == "__main__":
    raise SystemExit(main())
