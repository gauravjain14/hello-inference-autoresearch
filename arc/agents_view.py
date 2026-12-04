"""The agents at work on a run, for the Run screen (GET /app/runs/{rid}/agents): each agent's lane, the lever it works
on, its state (running, done, failed, or lost when its process is gone without a done record), when it started and
ended, its turns and spend, its report, and its last action read from the tail of its own stream (the newest tool call
or message, with the stream file's last write as the time). Read from the run's own home; nothing here writes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from arc import stages_app

TAIL_BYTES = 256 * 1024


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (TypeError, ValueError, ProcessLookupError):
        return False
    except PermissionError:
        return True


def _read(d: Path, stream: str) -> list[dict]:
    f = d / "ledger" / f"{stream}.jsonl"
    out = []
    if f.exists():
        for ln in f.read_text().splitlines():
            try:
                x = json.loads(ln)
            except ValueError:
                continue
            out.append(x.get("rec", x) if isinstance(x, dict) else {})
    return out


def _say(tool: str, inp: dict) -> str:
    """One line for a tool call, in the words a person would use."""
    if tool == "Bash":
        return f"ran: {inp.get('description') or str(inp.get('command') or '')[:120]}"
    if tool in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        return f"edited {Path(str(inp.get('file_path') or inp.get('notebook_path') or '')).name}"
    if tool == "Read":
        return f"read {Path(str(inp.get('file_path') or '')).name}"
    if tool in ("Grep", "Glob"):
        return f"searched for {str(inp.get('pattern') or '')[:80]}"
    if tool in ("Agent", "Task"):
        return f"asked a helper: {str(inp.get('description') or '')[:80]}"
    return tool.split("__")[-1].replace("_", " ")


def last_action(stream: Path) -> dict | None:
    """The newest tool call or message in an agent's stream-json file, with the file's last write time."""
    try:
        size = stream.stat().st_size
        with stream.open("rb") as fh:
            fh.seek(max(0, size - TAIL_BYTES))
            lines = fh.read().decode("utf-8", "replace").splitlines()
        mtime = stream.stat().st_mtime
    except OSError:
        return None
    for ln in reversed(lines):
        try:
            x = json.loads(ln)
        except ValueError:
            continue
        if x.get("type") != "assistant":
            continue
        for c in reversed((x.get("message") or {}).get("content") or []):
            if c.get("type") == "tool_use":
                return {"what": _say(str(c.get("name") or ""), c.get("input") or {}), "t": mtime}
            if c.get("type") == "text" and str(c.get("text") or "").strip():
                return {"what": "wrote: " + str(c["text"]).strip().split("\n")[0][:160], "t": mtime}
    return {"what": None, "t": mtime}


def agents(rid: str) -> dict:
    d = stages_app.run_dir(rid)
    if d is None:
        raise FileNotFoundError(rid)
    out: dict[str, dict] = {}
    for r in _read(d, "agents"):
        a = r.get("agent")
        if not a:
            continue
        e = out.setdefault(a, {"id": a, "lane": r.get("lane"), "lever": None, "state": "running", "started": None, "ended": None, "turns": None,
                               "cost_usd": None, "budget_usd": None, "report": None, "attempt": 1, "last": None, "stream": None, "brief": None, "_pid": None})
        k, t = r.get("kind"), stages_app._t(r.get("t"))
        if k == "agent_start":
            e.update(started=t, lever=r.get("lever"), budget_usd=r.get("budget_usd"), stream=r.get("stream_file"), brief=r.get("brief"), _pid=r.get("pid"),
                     state="running", ended=None)
        elif k == "agent_resumed":
            e.update(attempt=r.get("attempt") or e["attempt"] + 1, _pid=r.get("pid") or e["_pid"], state="running", ended=None)
        elif k == "agent_report":
            e["report"] = r.get("summary")
        elif k == "agent_done":
            e.update(state="done" if r.get("subtype", "success") == "success" else "failed", ended=t, turns=r.get("turns"), cost_usd=r.get("cost_usd"))
            e["report"] = e["report"] or r.get("result")
    home = d.parent.parent
    for e in out.values():
        if e["state"] == "running" and not _pid_alive(e["_pid"]):
            e["state"] = "lost"
        e.pop("_pid")
        if e["stream"]:
            e["last"] = last_action(home / e["stream"])
        e["report"] = (str(e["report"])[:600] if e["report"] else None)
    rows = sorted(out.values(), key=lambda e: ({"running": 0, "lost": 1, "failed": 2, "done": 3}[e["state"]], -(e["started"] or 0)))
    return {"run": rid, "agents": rows, "running": sum(1 for e in rows if e["state"] == "running"),
            "source": str((d / "ledger" / "agents.jsonl")).split("Compilers/")[-1]}
