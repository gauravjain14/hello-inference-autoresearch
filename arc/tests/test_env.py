"""Tests for portable environment & backend resolution (arc/env.py + arc/agents.py)."""
from __future__ import annotations

import os
from pathlib import Path

from arc import agents, env as arc_env


def test_python_and_modal_bin_never_hardcode_user_home():
    py = arc_env.python_bin()
    assert py and Path(py).name.startswith("python")
    mod = arc_env.modal_bin()
    assert mod and "modal" in Path(mod).name


def test_load_user_env_reads_config_without_clobbering(tmp_path, monkeypatch):
    cfg = tmp_path / "env"
    cfg.write_text(
        "# comment\n"
        "export ARC_TEST_FOO='hello_arc'\n"
        "ARC_TEST_BAR=\"already_set_should_win\"\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(arc_env, "USER_CONFIG_PATH", cfg)
    monkeypatch.delenv("ARC_TEST_FOO", raising=False)
    monkeypatch.setenv("ARC_TEST_BAR", "from_shell")

    loaded = arc_env.load_user_env(override=False)
    assert loaded["ARC_TEST_FOO"] == "hello_arc"
    assert os.environ["ARC_TEST_FOO"] == "hello_arc"
    assert os.environ["ARC_TEST_BAR"] == "from_shell"


def test_mixed_orchestrator_and_agent_backends(tmp_path, monkeypatch):
    fake_agy = tmp_path / "agy"
    fake_claude = tmp_path / "claude"
    fake_agy.write_text("#!/bin/sh\n")
    fake_claude.write_text("#!/bin/sh\n")
    monkeypatch.setattr(agents, "AGY", str(fake_agy))
    monkeypatch.setattr(agents, "CLAUDE", str(fake_claude))
    monkeypatch.setenv("ARC_AGY", str(fake_agy))

    # Neon orchestrator + Claude Code agents
    monkeypatch.setenv("ARC_ORCHESTRATOR_BACKEND", "agy")
    monkeypatch.setenv("ARC_AGENT_BACKEND", "claude")
    assert agents.orchestrator_backend() == "agy"
    assert agents.active_backend() == "claude"

    # Neon all-in
    monkeypatch.setenv("ARC_ORCHESTRATOR_BACKEND", "neon")
    monkeypatch.setenv("ARC_AGENT_BACKEND", "neon")
    assert agents.orchestrator_backend() == "agy"
    assert agents.active_backend() == "agy"


def test_optional_sibling_repos_return_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("ARC_KAR_REPO", str(tmp_path / "missing-kar"))
    monkeypatch.setenv("ARC_IO_REPO", str(tmp_path / "missing-io"))
    assert arc_env.kar_repo() is None
    assert arc_env.io_repo() is None
