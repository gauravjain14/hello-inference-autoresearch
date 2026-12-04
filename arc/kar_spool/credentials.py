"""The arc-spool driver must never be able to reach Modal credentials or the orchestrator's signing keys.

kar's driver runs task code (it imports a task's shapes and inputs modules) and starts agents, all inside the lane's
sandbox (arc/sandbox.py). That sandbox builds the environment from scratch, mounts no part of the user's home, and
does not mount the orchestrator's state folder, <ARC_HOME>/state, which holds the keys that sign verdicts. So inside
it no Modal token variable, no Modal config file and no state folder can be found. Finding one means this process is
not in that sandbox, or the sandbox leaks; either way the backend refuses to start.

Only presence is checked: no file is opened and no variable's value is read.
"""
from __future__ import annotations

import os
import pwd

ENV = ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET")
STATE_KEYS = ("job_verdict_key", "orchestrator_key")


class CredentialsVisible(RuntimeError):
    pass


def config_files() -> list[str]:
    """Where a Modal config can be: $MODAL_CONFIG_PATH, ~/.modal.toml under $HOME, and under the account's own home
    folder (task code can open it by absolute path even when $HOME points elsewhere)."""
    paths = [os.path.expanduser("~/.modal.toml"), os.path.join(pwd.getpwuid(os.getuid()).pw_dir, ".modal.toml")]
    if os.environ.get("MODAL_CONFIG_PATH"):
        paths.append(os.environ["MODAL_CONFIG_PATH"])
    return list(dict.fromkeys(paths))


def orchestrator_states() -> list[str]:
    """Where the orchestrator's state folder can be: under $ARC_HOME, and under arc.ledger.ROOT (the home this
    process's arc code uses, fixed when it was imported)."""
    from arc import ledger
    homes = [os.environ["ARC_HOME"]] if os.environ.get("ARC_HOME") else []
    return list(dict.fromkeys(os.path.join(h, "state") for h in homes + [str(ledger.ROOT)]))


def visible() -> list[str]:
    """The credentials and signing keys this process could read."""
    keys = [p for state in orchestrator_states() for p in (state, *(os.path.join(state, k) for k in STATE_KEYS))]
    return ([f"${k}" for k in ENV if k in os.environ] + [p for p in config_files() if os.access(p, os.R_OK)]
            + [p for p in keys if os.access(p, os.R_OK)])


def require_none() -> None:
    found = visible()
    if found:
        raise CredentialsVisible(
            f"Modal credentials or the orchestrator's signing keys are visible to this process ({', '.join(found)}). "
            "The arc-spool backend runs only where they are not: inside the lane's sandbox, where every GPU job goes "
            "through the orchestrator.")
