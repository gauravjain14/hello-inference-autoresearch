"""The lock inside the job (infra/launcher/job.py): a standard AgentX job is held to the file before any GPU, and the
command each load really ran is checked again afterwards."""
from __future__ import annotations

from arc import fixed_benchmark as fb
from arc.spec import RunSpec
from infra.launcher import job

ARGV = dict(url="http://x", model="m", tokenizer="t", out_dir="/o", metrics_url=None)


def _spec(**wl):
    return RunSpec(model="thinkingmachines/Inkling-2-Mini", hardware={"gpu": "H200", "count": 1},
                   workload={"kind": "agentx", "mode": "official", "conc": [16], **wl})


def test_the_fixed_job_passes():
    assert job._fixed_lock(_spec(), [16], 3600, "fixed") is None


def test_a_short_official_job_is_refused_before_any_gpu():
    assert "measured time" in job._fixed_lock(_spec(), [16], 1200, None)


def test_a_named_benchmark_in_fast_mode_is_refused():
    assert "mode" in job._fixed_lock(_spec(mode="fast"), [16], 3600, "fixed")


def test_a_load_outside_the_file_is_refused():
    assert "loads" in job._fixed_lock(_spec(), [3], 3600, "v0")


def test_a_fast_tuning_job_is_not_held_to_the_file():
    assert job._fixed_lock(_spec(mode="fast"), [16], 1200, None) is None  # it is never shown as the benchmark


def test_the_command_that_ran_is_checked_again():
    good = {"conc": 16, "argv": fb.argv(conc=16, **ARGV)[1:]}
    short = {"conc": 1, "argv": [*fb.argv(conc=1, **ARGV)[1:], "--unsafe-override"]}
    assert fb.check_points([good]) == [] and good["fixed_benchmark"] is True
    bad = fb.check_points([good, short])
    assert len(bad) == 1 and "unsafe" in bad[0] and short["fixed_benchmark"] is False
    assert fb.check_points([{"conc": 4}]) == ["c4: no recorded command"]


def test_several_loads_in_one_standard_job_are_refused():
    assert "one load per server" in job._fixed_lock(_spec(), [16, 1], 3600, None)


def test_the_default_workload_is_the_standard_one():
    from arc.spec import Workload
    w = Workload()
    assert (w.mode, w.duration) == ("official", 3600)
    assert fb.check_run(w.model_dump()) == []


def test_both_engines_scored_loads_name_the_server_metrics():
    """The reference's and our engine's scored loads give the harness the server's /metrics address alike (the
    diagnostic pass, never scored, is the only load without it)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "infra" / "launcher"
    assert 'metrics_url=f"{base}/metrics"' in (root / "vllm_app.py").read_text()
    resin = (root / "resin_app.py").read_text()
    assert resin.count('metrics_url=f"{base}/metrics"') == 1 and resin.count("metrics_url=None") == 1
