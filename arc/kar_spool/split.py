"""The driver/agent sandbox split for kar, installed at runtime (kar stays read-only).

kar's driver checks verified GPU results and scores candidates; kar's coding agents are the ones scored. They share a
uid, so each agent runs in a narrower view of the driver's sandbox (arc/sandbox_nest.py --kar-agent): its lane folder,
its request inbox and its HOME writable, the rest of the workspace read-only, the run folder outside the workspace
hidden. install() makes kar work that way:

  - the request queue: kar.run.server.serve becomes queue.serve (inboxes per lane, answers only the driver writes);
  - each lane's tool, ./lanes/<lane>/kar: kar.run.session.Run._shim writes a script that starts client.py by path
    under `python -I`, with no in-process fallback, and creates the lane's inbox; the workspace's own ./kar sends
    agents to their lane's tool;
  - the agents: kar.agents.drive.command wraps each agent's command in
    `python -I <nest> --kar-agent RUN LANE --home RUN/ws/home/LANE --ro <arc> -- ...`, with HOME set to that
    folder, which it creates. --ro keeps the arc code the lane tool runs (client.py) visible in the view, even where
    the view's fresh /tmp would cover it. A session without a lane (kar's task writer) is refused.

The nest is arc/sandbox_nest.py, in the same arc package as this code; in dev mode (mode.py) $ARC_KAR_SPOOL_NEST
may name another, for tests.
"""
from __future__ import annotations

import inspect
import os
import shlex
import sys
from pathlib import Path

from arc.kar_spool import mode, queue

CLIENT = Path(__file__).resolve().parent / "client.py"
NEST_ENV = "ARC_KAR_SPOOL_NEST"
SHAPES = {"serve": ["root", "stop", "log"], "_shim": ["self", "path", "lane"],
          "command": ["agent", "agent_cmd", "prompt", "prompt_file", "ws", "model", "usd", "tool", "writes", "lane"]}

_kar_command = None
kar_originals: dict = {}      # what install() replaced, by name


def nest() -> str:
    """The launcher of an agent's narrower view."""
    if mode.dev() and os.environ.get(NEST_ENV):
        return os.environ[NEST_ENV]
    return str(Path(__file__).resolve().parents[1] / "sandbox_nest.py")


def lane_tool(self, path, lane=None):
    """kar's Run._shim: a lane's ./lanes/<lane>/kar starts client.py; the workspace's ./kar only points there."""
    if lane:
        os.makedirs(self.w("queue", "in", lane), exist_ok=True)
        body = (f"# lane {lane}'s command: requests go to kar's driver through the split queue "
                "(arc/kar_spool/queue.py)\n"
                f"exec {shlex.quote(sys.executable)} -I {shlex.quote(str(CLIENT))} "
                f"\"$(cd \"$(dirname \"$0\")/../..\" && pwd)\" {shlex.quote(lane)} \"$@\"\n")
    else:
        body = ("# the workspace's command: in the sandbox split every command goes through a lane's own tool\n"
                "echo \"use your lane's tool, ./lanes/<lane>/kar: kar's driver runs every command\" >&2\nexit 2\n")
    with open(path, "w") as f:
        f.write("#!/bin/sh\n" + body)
    os.chmod(path, 0o755)


def agent_command(*args, **kwargs):
    """kar's drive.command, wrapped: the agent's command runs in its lane's view, with its own HOME."""
    cmd, env, kind, stdin_text = _kar_command(*args, **kwargs)
    bound = inspect.signature(_kar_command).bind(*args, **kwargs)
    bound.apply_defaults()
    ws, lane = os.path.abspath(bound.arguments["ws"]), bound.arguments["lane"]
    if not lane:
        raise RuntimeError("kar agent sessions run only in a lane's view (the sandbox split); this one has no lane")
    launcher = nest()
    if not os.path.isfile(launcher):
        raise RuntimeError(f"no {launcher}: kar's agents run only in their lane's view")
    home = os.path.join(ws, "home", lane)
    os.makedirs(home, exist_ok=True)
    wrapped = [sys.executable, "-I", launcher, "--kar-agent", os.path.dirname(ws), lane, "--home", home,
               "--ro", str(CLIENT.parents[1]), "--", *cmd]
    return wrapped, {**env, "HOME": home}, kind, stdin_text


def check_kar(server, session, drive) -> None:
    """Refuse a kar whose request server, lane-tool writer or agent command is not the shape this wraps."""
    found = {"serve": server.serve, "_shim": session.Run._shim, "command": drive.command}
    bad = [name for name, fn in found.items() if list(inspect.signature(fn).parameters) != SHAPES[name]]
    if bad:
        raise RuntimeError(f"kar's {', '.join(bad)} changed shape: the arc-spool sandbox split needs a review for "
                           "this kar")


def install():
    """Install the split (once per process)."""
    global _kar_command
    from kar.agents import drive
    from kar.run import server, session
    if drive.command is agent_command:
        return
    check_kar(server, session, drive)
    kar_originals.update(serve=server.serve, _shim=session.Run._shim, command=drive.command)
    _kar_command = drive.command
    server.serve, session.Run._shim, drive.command = queue.serve, lane_tool, agent_command
