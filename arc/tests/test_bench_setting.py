"""A quality gate runs a named setting's own serving config, whole, and says so (infra/bench/launch.py; the lead,
2026-12-03 20:10: the gates had run the harness's own sizes, max_batch 64 and context 131,072, not the settings')."""
from __future__ import annotations

import pytest

from infra.bench import launch


def test_the_setting_gives_its_whole_engine_config():
    over, env = launch.setting("release")
    assert over["max_batch"] == 32 and over["context"] == 1_048_576 and over["draft_tokens"] == 7 and env == {}
    assert launch.setting(None) == ({}, {})


def test_the_read_back_must_be_the_setting_s_config():
    want = {"context": 1_048_576, "max_batch": 32, "chunk": 8192}
    assert launch.config_check(want, {**want, "gmu": 0.9})["ok"] is True
    bad = launch.config_check(want, {"context": 131_072, "max_batch": 64, "chunk": 8192})
    assert bad["ok"] is False and set(bad["differs"]) == {"context", "max_batch"}
    assert launch.config_check(want, None)["ok"] is False


@pytest.mark.parametrize("what", ["inkling-ours", "he32-ours", "trace-ours"])
def test_a_gate_without_a_named_setting_is_refused(monkeypatch, what):
    monkeypatch.setattr("sys.argv", ["launch", what])
    with pytest.raises(SystemExit) as e:
        launch.main()
    assert "refused" in str(e.value) and "named setting" in str(e.value)
