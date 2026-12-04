"""An agent the model API cuts off (a 429 rate limit) is paused and its session resumed, not judged as done."""
from __future__ import annotations

import os
import subprocess

from arc import agents
from arc.tests.test_launcher_dry import PY, _create, _env, _stream, home  # noqa: F401


def test_the_429_text_is_recognized_and_nothing_else():
    assert agents.api_limited({"result": "API Error: Request rejected (429) · This request would exceed your account's "
                                         "rate limit. Please try again later."})
    assert agents.api_limited({"result": "API Error: 529 Overloaded"})
    assert not agents.api_limited({"result": "Port done; the gate failed: KeyError 'prefill'"})
    assert not agents.api_limited({"result": None})


def test_resume_uses_the_same_session():
    argv = agents.claude_argv("go on", 5.0, "sess-1", resume=True)
    assert argv[argv.index("--resume") + 1] == "sess-1" and "--session-id" not in argv
    argv = agents.claude_argv("start", 5.0, "sess-2")
    assert argv[argv.index("--session-id") + 1] == "sess-2" and "--resume" not in argv


def test_a_port_agent_cut_off_by_the_api_is_paused_and_resumed(home):  # noqa: F811
    rid = _create(home, {"model": "Qwen/Qwen3-30B-A3B-Instruct-2507", "stage": "v0", "dry_run": True,
                         "workload": {"kind": "agentx", "mode": "official", "conc": [16]}})
    p = subprocess.run([PY, "-m", "arc.orchestrator", rid], cwd=home, env={**_env(home), "ARC_MOCK_API_LIMIT": "1"},
                       timeout=900, capture_output=True, text=True)
    rows = [r for r in _stream(home, rid, "agents") if r.get("agent") == "port-r0-1"]
    kinds = [r["kind"] for r in rows]
    assert kinds[:3] == ["agent_start", "agent_paused", "agent_resumed"], (kinds, rid, p.stderr[-3000:])
    assert kinds[-1] == "agent_done" and kinds.count("agent_done") == 1, kinds
    assert "429" in rows[1]["reason"] and not agents.api_limited(rows[-1])  # it ended by its own work
    assert rows[2]["session"] == rows[0]["session"]  # the same session continued
    assert (home / "runs" / rid / "agents" / "port-r0-1" / "resume-1.md").exists()
    assert (home / "runs" / rid / "agents" / "port-r0-1" / "brief.md").read_text().startswith("# Lane brief")
