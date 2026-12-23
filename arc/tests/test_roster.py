"""Tests for configurable agent roster (orchestrator + allowed subagent model types & caps) and dsh backend."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arc import agents, roster


def _single_deepseek_roster(max_total: int = 4, max_count: int = 4) -> roster.AgentRosterConfig:
    return roster.AgentRosterConfig.model_validate(
        {
            "orchestrator": {"backend": "claude", "model": "claude-opus-5-6", "effort": "high"},
            "reviewer": {"backend": "claude", "model": "claude-opus-5-6", "effort": "high"},
            "max_total_agents": max_total,
            "subagents": [
                {
                    "id": "deepseek-v4.1-flash-1214",
                    "backend": "dsh",
                    "model": "deepseek/deepseek-v4.1-flash-1214",
                    "provider": "openrouter",
                    "reasoning": "high",
                    "max_count": max_count,
                }
            ],
        }
    )


def _mixed_roster() -> roster.AgentRosterConfig:
    return roster.AgentRosterConfig.model_validate(
        {
            "orchestrator": {"backend": "claude", "model": "claude-opus-5-6", "effort": "high"},
            "max_total_agents": 4,
            "subagents": [
                {
                    "id": "deepseek-v4.1-flash-1214",
                    "backend": "dsh",
                    "model": "deepseek/deepseek-v4.1-flash-1214",
                    "provider": "openrouter",
                    "reasoning": "high",
                    "max_count": 3,
                    "preferred_lanes": ["kernels", "step"],
                },
                {
                    "id": "gpt-6-astra",
                    "backend": "codex",
                    "model": "gpt-6-astra",
                    "effort": "xhigh",
                    "max_count": 2,
                    "preferred_lanes": ["runtime", "sched"],
                },
                {
                    "id": "neon",
                    "backend": "agy",
                    "effort": "high",
                    "max_count": 2,
                    "preferred_lanes": ["specdec"],
                },
            ],
        }
    )


def test_single_subagent_strict_enforcement():
    cfg = _single_deepseek_roster(max_total=4, max_count=4)
    assert cfg.effective_max_agents() == 4
    assert cfg.effective_reviewer().model == "claude-opus-5-6"

    proposed = [
        ("kernels-r9", {"lane": "kernels", "subagent": "deepseek-v4.1-flash-1214"}),
        ("step-r9", {"lane": "step", "subagent": "gpt-6-astra"}),  # disallowed -> reassigned
        ("sched-r9", {"lane": "sched"}),  # omitted -> assigned allowed
        ("runtime-r9", {"lane": "runtime", "subagent": "deepseek/deepseek-v4.1-flash-1214"}),  # matched by model slug
        ("arith-r9", {"lane": "arith"}),  # exceeds max_total_agents=4 -> trimmed
    ]
    assigned, notes = roster.assign_subagents(cfg, proposed)
    assert len(assigned) == 4
    assert [name for name, _, _ in assigned] == ["kernels-r9", "step-r9", "sched-r9", "runtime-r9"]
    assert all(sub.id == "deepseek-v4.1-flash-1214" and sub.backend == "dsh" for _, _, sub in assigned)
    assert any("trimmed 5 proposed lanes" in n for n in notes)
    assert any("disallowed subagent 'gpt-6-astra'" in n for n in notes)


def test_mixed_roster_flexible_ratio_and_per_type_caps():
    cfg = _mixed_roster()
    assert cfg.effective_max_agents() == 4
    # Reviewer defaults to orchestrator when omitted
    assert cfg.effective_reviewer().backend == "claude"
    assert cfg.effective_reviewer().model == "claude-opus-5-6"

    # Orchestrator chooses 2x DeepSeek + 1x Astra + 1x Neon
    proposed = [
        ("kernels-r9", {"lane": "kernels", "subagent": "deepseek-v4.1-flash-1214"}),
        ("step-r9", {"lane": "step", "subagent": "deepseek-v4.1-flash-1214"}),
        ("runtime-r9", {"lane": "runtime", "subagent": "gpt-6-astra"}),
        ("specdec-r9", {"lane": "specdec", "subagent": "neon"}),
    ]
    assigned, notes = roster.assign_subagents(cfg, proposed)
    assert notes == []
    assert [sub.id for _, _, sub in assigned] == [
        "deepseek-v4.1-flash-1214",
        "deepseek-v4.1-flash-1214",
        "gpt-6-astra",
        "neon",
    ]

    # Orchestrator tries 4x DeepSeek, exceeding deepseek max_count=3 -> 4th reassigned to remaining capacity
    over_proposed = [
        ("k1", {"lane": "kernels", "subagent": "deepseek-v4.1-flash-1214"}),
        ("k2", {"lane": "step", "subagent": "deepseek-v4.1-flash-1214"}),
        ("k3", {"lane": "arith", "subagent": "deepseek-v4.1-flash-1214"}),
        ("r4", {"lane": "runtime", "subagent": "deepseek-v4.1-flash-1214"}),
    ]
    assigned2, notes2 = roster.assign_subagents(cfg, over_proposed)
    ids2 = [sub.id for _, _, sub in assigned2]
    assert ids2.count("deepseek-v4.1-flash-1214") == 3
    assert ids2[3] == "gpt-6-astra"  # preferred_lanes=["runtime", "sched"]
    assert any("already at max_count=3" in n for n in notes2)


def test_effective_max_agents_capped_by_subagent_sum():
    cfg = _single_deepseek_roster(max_total=8, max_count=3)
    assert cfg.effective_max_agents() == 3


def test_duplicate_subagent_id_rejected():
    with pytest.raises(ValueError, match="Duplicate subagent id"):
        roster.AgentRosterConfig.model_validate(
            {
                "orchestrator": {"backend": "claude"},
                "max_total_agents": 4,
                "subagents": [
                    {"id": "ds", "backend": "dsh", "max_count": 2},
                    {"id": "DS", "backend": "dsh", "max_count": 2},
                ],
            }
        )


def test_roster_discovery_precedence(tmp_path: Path, monkeypatch):
    rid = "test-run-roster"
    (tmp_path / "runs" / rid).mkdir(parents=True)
    (tmp_path / "state").mkdir(parents=True)

    # 4. state/agent_roster.json (lowest priority)
    state_p = tmp_path / "state" / "agent_roster.json"
    state_p.write_text(json.dumps(_mixed_roster().model_dump()))
    assert roster.resolve_roster_path(rid, root=tmp_path) == state_p

    # 3. spec.lanes.roster_config beats state/agent_roster.json
    custom_p = tmp_path / "custom_roster.json"
    custom_p.write_text(json.dumps(_single_deepseek_roster(max_total=3, max_count=3).model_dump()))
    (tmp_path / "runs" / rid / "spec.json").write_text(
        json.dumps({"lanes": {"roster_config": str(custom_p)}})
    )
    assert roster.resolve_roster_path(rid, root=tmp_path) == custom_p
    assert roster.load_roster(rid, root=tmp_path).effective_max_agents() == 3

    # 2. runs/<rid>/agent_roster.json beats spec.lanes.roster_config
    run_p = tmp_path / "runs" / rid / "agent_roster.json"
    run_p.write_text(json.dumps(_single_deepseek_roster(max_total=4, max_count=4).model_dump()))
    assert roster.resolve_roster_path(rid, root=tmp_path) == run_p
    assert roster.load_roster(rid, root=tmp_path).effective_max_agents() == 4

    # 1. ARC_ROSTER_CONFIG beats all
    env_p = tmp_path / "env_roster.json"
    env_p.write_text(json.dumps(_single_deepseek_roster(max_total=2, max_count=2).model_dump()))
    monkeypatch.setenv("ARC_ROSTER_CONFIG", str(env_p))
    assert roster.resolve_roster_path(rid, root=tmp_path) == env_p
    assert roster.load_roster(rid, root=tmp_path).effective_max_agents() == 2


def test_format_roster_for_prompt_single_vs_mixed():
    s_txt = roster.format_roster_for_prompt(_single_deepseek_roster())
    assert "STRICT POLICY" in s_txt
    assert "deepseek-v4.1-flash-1214" in s_txt
    assert "max_total_agents=4" in s_txt

    m_txt = roster.format_roster_for_prompt(_mixed_roster())
    assert "FLEXIBLE RATIO POLICY" in m_txt
    assert "gpt-6-astra" in m_txt
    assert "neon" in m_txt


def test_agents_roster_hooks(tmp_path: Path, monkeypatch):
    env_p = tmp_path / "roster.json"
    env_p.write_text(json.dumps(_single_deepseek_roster().model_dump()))
    monkeypatch.setenv("ARC_ROSTER_CONFIG", str(env_p))

    assert agents.orchestrator_backend() == "claude"
    assert agents.orchestrator_claude_flags() == ["--model", "claude-opus-5-6", "--effort", "high"]
    assert agents.reviewer_config() == ("claude", "claude-opus-5-6", "high")
    assert agents.active_backend() == "dsh"


def test_build_dsh_patch_providers(tmp_path: Path):
    p_or = tmp_path / "or.patch.yml"
    key_env, pid = agents.build_dsh_patch(
        p_or, model="deepseek/deepseek-v4.1-flash-1214", reasoning="high", provider="openrouter"
    )
    assert key_env == "OPENROUTER_API_KEY"
    assert pid == "openrouter-ds"
    txt = p_or.read_text()
    assert "thinkingFormat: openrouter" in txt
    assert "baseURL: https://openrouter.ai/api/v1" in txt
    assert "id: deepseek/deepseek-v4.1-flash-1214" in txt

    p_ds = tmp_path / "ds.patch.yml"
    key_env2, pid2 = agents.build_dsh_patch(
        p_ds, model="deepseek-reasoner", reasoning="high", provider="deepseek"
    )
    assert key_env2 == "DEEPSEEK_API_KEY"
    assert pid2 == "deepseek-direct"
    assert "baseURL: https://api.deepseek.com/v1" in p_ds.read_text()

    p_vc = tmp_path / "vc.patch.yml"
    key_env3, pid3 = agents.build_dsh_patch(
        p_vc, model="deepseek/deepseek-v4.1-flash-1214", reasoning="high", provider="vercel"
    )
    assert key_env3 == "AI_GATEWAY_API_KEY"
    assert pid3 == "vercel-ds"
    assert "baseURL: https://ai-gateway.vercel.sh/v1" in p_vc.read_text()


def test_dsh_stream_parsing_and_api_limited(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(agents, "ROOT", tmp_path)
    rid, ag = "r-dsh", "kernels-r9"
    d = tmp_path / "runs" / rid / "agents" / ag
    d.mkdir(parents=True)
    events = [
        {"type": "session", "sessionId": "session-abc-123", "cwd": "/tmp/work"},
        {"type": "status", "phase": "turn_start", "turn": 1},
        {"type": "status", "phase": "step_start", "turn": 1, "step": 1},
        {"type": "tool_call", "callId": "c1", "tool": "read", "input": {"file_path": "x.py"}},
        {"type": "status", "phase": "step_end", "turn": 1, "step": 1, "usage": {"inputTokens": 1000, "outputTokens": 150, "cacheReadTokens": 500}},
        {"type": "status", "phase": "step_start", "turn": 1, "step": 2},
        {"type": "tool_call", "callId": "c2", "tool": "bash", "input": {"command": "pytest"}},
        {"type": "status", "phase": "step_end", "turn": 1, "step": 2, "usage": {"inputTokens": 200, "outputTokens": 250, "cacheReadTokens": 1200}},
        {"type": "text", "text": "Implemented fused kernel and passed gate."},
        {"type": "final", "sessionId": "session-abc-123", "reason": {"kind": "completed"}, "text": "Implemented fused kernel and passed gate."},
    ]
    (d / "stream.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")

    assert agents.session_id(rid, ag) == "session-abc-123"
    out = agents.outcome(rid, ag)
    assert out["subtype"] == "success"
    assert out["turns"] == 2
    assert out["tool_calls"] == 2
    assert out["usage"] == {
        "input_tokens": 1200,
        "output_tokens": 400,
        "thinking_tokens": 0,
        "cache_read_tokens": 1700,
    }
    assert "Implemented fused kernel" in out["result"]
    assert agents.result_text(rid, ag) == "Implemented fused kernel and passed gate."

    # Fatal 401/402/403 should NOT trigger transient api_limited retry loops
    assert not agents.api_limited({"result": '401: {"message":"User not found.","code":401}'})
    assert not agents.api_limited({"result": "402: This request requires more credits"})
    assert not agents.api_limited({"result": "403: Free tier users do not have access to this model"})
    # Transient 429 / 503 SHOULD trigger api_limited retry
    assert agents.api_limited({"result": "PI_AI_ERROR: 429 rate limit exceeded"})
    assert agents.api_limited({"result": "PI_AI_ERROR: 503 Provider returned error"})


def test_model_proxy_prefers_dotenv_anthropic_api_key_over_oauth(tmp_path: Path, monkeypatch):
    from arc import model_proxy

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / ".credentials.json").write_text(
        json.dumps({"claudeAiOauth": {"accessToken": "oauth-tok"}})
    )
    # Without .env key -> OAuth
    assert model_proxy.credentials() == {"authorization": "Bearer oauth-tok"}
    # With .env ANTHROPIC_API_KEY -> API x-api-key wins over OAuth
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=sk-ant-test-123\n")
    assert model_proxy.credentials() == {"x-api-key": "sk-ant-test-123"}


def test_fast_base_tag_includes_micro_bench_hash(tmp_path: Path, monkeypatch):
    from arc import orchestrator

    monkeypatch.setattr(orchestrator, "CODE", tmp_path)
    mb = tmp_path / "infra" / "launcher" / "micro_bench.py"
    mb.parent.mkdir(parents=True)
    mb.write_text("# v2\n")
    orch = object.__new__(orchestrator.Orchestrator)
    t1 = orch._fast_base_tag("d28558f3053c2313", {"mode": "micro"})
    mb.write_text("# v3 isolated sweeps\n")
    t2 = orch._fast_base_tag("d28558f3053c2313", {"mode": "micro"})
    assert t1.startswith("micro-base-d28558f3-")
    assert t2.startswith("micro-base-d28558f3-")
    assert t1 != t2
    assert orch._fast_base_tag("d28558f3053c2313", {"mode": "fast"}) == "fast-base-d28558f3"
