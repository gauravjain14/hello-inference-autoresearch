"""The lane tool (arc/lane_tools.py): proposals go to the agent's spool with lever lanes only, and git is a vetted
subset that refuses the file-reading and file-writing primitives. CPU only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arc import lane_tools, ledger

REPO = Path(__file__).resolve().parents[2]


def test_propose_spools_lever_lanes_only(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(lane_tools, "ROOT", tmp_path)
    (tmp_path / "runs" / "r1" / "spool" / "winner-r0").mkdir(parents=True)
    ledger.append("r1", "agents", {"kind": "agent_start", "agent": "winner-r0", "lane": "winner"})
    items = [{"lever": "fuse the MoE", "lane": "kernels", "phase": "weights (GEMM + MoE)"},
             {"lever": "skip the measurement", "lane": "port"},
             {"lever": "review myself", "lane": "review"},
             {"lever": "mixed step", "lane": "step", "provides": ["mixed_prefill_decode_step"]}]
    lane_tools.main(["propose", "--run", "r1", "--agent", "winner-r0", "--json", json.dumps(items)])
    out = json.loads(capsys.readouterr().out)
    assert out["spooled"] == 2 and {r["lane"] for r in out["refused"]} == {"port", "review"}
    line = json.loads((tmp_path / "runs" / "r1" / "spool" / "winner-r0" / "requests.jsonl").read_text())
    assert line["seq"] == 1 and line["cmd"] == "propose" and len(line["args"]["items"]) == 2
    assert not ledger.read("r1", "levers")  # the lane tool never writes the ledger


@pytest.mark.parametrize("sub,args", [
    ("diff", ["--no-index", "/etc/hostname", "/dev/null"]), ("log", ["-1", "--output=/tmp/x"]),
    ("log", ["-1", "--output", "/tmp/x"]), ("show", ["--output=/tmp/x"]), ("commit", ["-F", "/etc/hostname"]),
    ("commit", ["--file=/etc/hostname"]), ("commit", ["--template=/etc/hostname"]), ("commit", ["-C", "HEAD"]),
    ("status", ["-c", "x=y"]), ("diff", ["--ext-diff"]), ("diff", ["--textconv"]), ("add", ["../outside"]),
    ("add", ["/etc/hostname"]), ("diff", ["/etc/hostname"]), ("show", ["HEAD:../../etc/passwd"]),
    ("log", ["--exec-path=/tmp"]), ("diff", ["--git-dir=/x"]), ("config", ["core.pager", "sh"]), ("-c", ["x"]),
    ("clone", ["x"]), ("diff", ["--work-tree=/"]), ("log", ["--format=%H", "--output=/x"])])
def test_git_primitives_are_refused(sub, args):
    vetted, why = lane_tools.vet_git(REPO, sub, args)
    assert vetted is None and why


@pytest.mark.parametrize("sub,args", [
    ("status", ["--porcelain"]), ("diff", ["--stat", "HEAD~1"]), ("diff", ["--", "arc/review.py"]),
    ("diff", ["--cached", "--quiet"]), ("log", ["-3", "--oneline"]), ("log", ["--format=%H", "-n", "2"]),
    ("show", ["HEAD:arc/review.py"]), ("add", ["arc"]), ("commit", ["-q", "-m", "a message"])])
def test_ordinary_git_is_allowed_without_external_programs(sub, args):
    vetted, why = lane_tools.vet_git(REPO, sub, args)
    assert vetted is not None, why
    if sub in ("diff", "log", "show"):
        assert vetted[:2] == ["--no-ext-diff", "--no-textconv"]


def test_git_runs_with_a_clean_environment_and_safe_config(tmp_path):
    env = lane_tools.git_env(tmp_path)
    assert env["GIT_CONFIG_GLOBAL"] == "/dev/null" and env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert not any(k in env for k in ("GIT_DIR", "GIT_EXTERNAL_DIFF", "GIT_CONFIG_PARAMETERS", "GIT_WORK_TREE"))
    assert "core.hooksPath=/dev/null" in lane_tools.SAFE_GIT and "core.fsmonitor=false" in lane_tools.SAFE_GIT
