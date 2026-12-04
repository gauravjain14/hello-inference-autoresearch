"""kar's command line with the arc-spool backend and the sandbox split installed. kar's driver, in its sandbox:

    python -I $ARC_HOME/arc/kar_spool/launch.py run RUN --agent claude --lanes N [budget options]

one request from the orchestrator (orchestrate.py):
    python -I $ARC_HOME/arc/kar_spool/launch.py orchestrate --task TASK --run RUN --cmd init|run|gap|profile|eval
                                                            --minutes M --agent claude --lanes 1
and any kar command the same way, for example
    python -I $ARC_HOME/arc/kar_spool/launch.py eval TASK cand.py --backend arc-spool:H200

Run by path: `python -I` ignores PYTHONPATH (and every PYTHON* variable) and puts no script folder on sys.path, so
this file puts its own repository root there; kar comes from $KAR_REPO, else arc.agents.KAR_REPO. Outside -I,
`python -m arc.kar_spool.launch` works too.

It refuses to start when Modal credentials or the orchestrator's signing keys are visible to this process
(credentials.py), and refuses kar's --detach, which re-executes `python -m kar` in a process without any of this. In
product mode (mode.py) it refuses to start unless kar's checkout is on a read-only mount, and runs GPU jobs only
through arc-spool: kar's local, modal and ssh backends are refused, whether a command names them or a run or kar's
config does. It installs the sandbox split (split.py): kar's request queue split into per-lane inboxes and
driver-written answers, each lane's tool a client of it, each agent in its lane's narrower view. Nothing it starts
writes Python bytecode (kar's checkout is read-only to us).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:      # run by path: this repository's root goes on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.dont_write_bytecode = True

from arc.kar_spool import credentials, install, mode, split  # noqa: E402


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        credentials.require_none()
    except credentials.CredentialsVisible as e:
        print(f"refusing to start: {e}", file=sys.stderr)
        return 2
    if "--detach" in argv:
        print("refusing --detach: kar would restart itself as `python -m kar`, without the arc-spool backend; run "
              "this launcher in the background instead", file=sys.stderr)
        return 2
    if not mode.dev():
        try:
            install.require_read_only_kar()
        except RuntimeError as e:
            print(f"refusing to start: {e}", file=sys.stderr)
            return 2
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    install.install(only=None if mode.dev() else install.KIND)
    split.install()
    if argv[:1] == ["orchestrate"]:
        from arc.kar_spool import orchestrate
        return orchestrate.main(argv[1:])
    from kar.cli import main as kar_main
    return kar_main(argv)


if __name__ == "__main__":
    sys.exit(main())
