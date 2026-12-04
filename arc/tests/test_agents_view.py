"""The agents at work on a run (arc/agents_view.py): state from the run's own agent records and the process, the last
action from the tail of the agent's stream, running first."""
from __future__ import annotations

import json
import os

import pytest

from arc import agents_view, ledger, stages_app


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.delenv("ARC_APP_HOMES", raising=False)
    monkeypatch.setattr(stages_app, "_worktrees", lambda: [])
    monkeypatch.setattr(stages_app, "_homes", None)
    monkeypatch.setattr(stages_app, "_index", None)
    rid = "r-1"
    s = tmp_path / "runs" / rid / "agents" / "a-live"
    s.mkdir(parents=True)
    (s / "stream.jsonl").write_text("\n".join(json.dumps(x) for x in (
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Looking at the kernel."}]}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "pytest -q", "description": "Run the kernel tests"}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "ok"}]}})) + "\n")
    ledger.append(rid, "agents", {"t": "2026-12-04T05:00:00-08:00", "kind": "agent_start", "agent": "a-done", "lane": "ktask", "pid": 999999999})
    ledger.append(rid, "agents", {"t": "2026-12-04T05:10:00-08:00", "kind": "agent_done", "agent": "a-done", "turns": 9, "cost_usd": 1.5, "result": "committed"})
    ledger.append(rid, "agents", {"t": "2026-12-04T05:20:00-08:00", "kind": "agent_start", "agent": "a-live", "lane": "kernels", "lever": "fuse",
                                  "pid": os.getpid(), "stream_file": f"runs/{rid}/agents/a-live/stream.jsonl", "budget_usd": 25.0})
    ledger.append(rid, "agents", {"t": "2026-12-04T05:21:00-08:00", "kind": "agent_start", "agent": "a-lost", "lane": "ksites", "pid": 999999999})
    return rid


def test_states_last_action_and_order(run):
    d = agents_view.agents(run)
    assert [(a["id"], a["state"]) for a in d["agents"]] == [("a-live", "running"), ("a-lost", "lost"), ("a-done", "done")]
    live = d["agents"][0]
    assert live["last"]["what"] == "ran: Run the kernel tests" and live["lever"] == "fuse" and live["budget_usd"] == 25.0
    assert d["agents"][2]["report"] == "committed" and d["agents"][2]["cost_usd"] == 1.5 and d["running"] == 1


def test_an_unknown_run_is_not_found(run):
    with pytest.raises(FileNotFoundError):
        agents_view.agents("nope")
