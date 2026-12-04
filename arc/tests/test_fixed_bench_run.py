"""The benchmark runner: one job per load in the file's order, the recipe's limits for each load, a refusal before any
GPU for any other setting, and every load recorded. No GPU: the job function is a fake."""
from __future__ import annotations

import pytest

from arc import fixed_bench_run as fr
from arc import fixed_benchmark as fb

DS = {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "revision": "314113f8a7dadb388215396ba5fbee2c610a04d6",
      "hardware": {"gpu": "H200", "count": 4}, "workload": {"kind": "agentx", "mode": "official", "conc": [16]}}


def test_one_job_per_load_in_the_file_s_order_with_the_recipe_s_limits():
    jobs = fr.plan(DS, "vllm", "fixed", [64, 1, 16, 128])
    assert [j["params"]["conc"] for j in jobs] == [[16], [1], [64], [128]]
    assert len({j["params"]["job_suffix"] for j in jobs}) == 4  # each its own job, folder and fresh server
    by = {j["params"]["conc"][0]: j["params"]["ref_serve_args"] for j in jobs}
    seqs = lambda a: a[a.index("--max-num-seqs") + 1]  # noqa: E731
    assert (seqs(by[1]), seqs(by[16]), seqs(by[64]), seqs(by[128])) == ("16", "32", "128", "256")
    assert all('"synthetic_acceptance_length": 3.51' in a[a.index("--speculative-config") + 1] for a in by.values())
    assert all("--no-enable-prefix-caching" not in a for a in by.values())
    assert jobs[0]["params"]["duration_s"] == 3600 and jobs[0]["params"]["ref_serve_env"]["VLLM_USE_RUST_FRONTEND"] == "1"
    assert "baseline" in jobs[0]["label"] and "c16" in jobs[0]["label"]


def test_v0_metrics_turn_speculation_off_and_keep_prefix_caching():
    """Prefix caching stays on in v0: with it off the harness's warm-up could not finish (docs/benchmark_fixed.md)."""
    j = fr.plan(DS, "vllm", "v0", [16])[0]
    a = j["params"]["ref_serve_args"]
    assert "--no-enable-prefix-caching" not in a and "--speculative-config" not in a
    assert j["server"]["prefix_cache"] is True and j["server"]["speculative"] is False


@pytest.mark.parametrize("change", [{"mode": "fast"}, {"duration_s": 1200}])
def test_another_workload_is_refused_before_any_job(change):
    ran = []
    with pytest.raises(fb.FixedBenchmarkError):
        fr.run("x", {**DS, "workload": {**DS["workload"], **change}}, "vllm", "fixed", [16],
               job_fn=lambda rid, j: ran.append(j) or {})
    assert ran == []


@pytest.mark.parametrize("loads", [[3], [256], [16, 5]])
def test_a_load_that_is_not_in_the_file_is_refused(loads):
    with pytest.raises(fb.FixedBenchmarkError):
        fr.plan(DS, "vllm", "fixed", loads)


def test_every_load_is_recorded(monkeypatch):
    recs = []
    monkeypatch.setattr(fr.ledger, "append", lambda rid, stream, rec: recs.append((stream, rec)))
    out = fr.run("x", DS, "vllm", "fixed", [1, 16], job_fn=lambda rid, j: {
        "app_id": "ap-1", "points": [{"conc": j["params"]["conc"][0], "tput_per_gpu": 1.0, "valid": True}]},
        log=lambda *a: None)
    assert [r["conc"] for r in out] == [16, 1]
    assert [r["kind"] for _, r in recs] == ["load_queued", "load_start", "load_done"] * 2  # queued, leased, done
    assert all(s == "benchmark" for s, _ in recs) and out[0]["measured"] == "measured"


def _server_metrics(tmp_path, name, value):
    import json
    d = tmp_path / "aiperf_artifacts"
    d.mkdir(parents=True, exist_ok=True)
    (d / "server_metrics_export.json").write_text(json.dumps({"metrics": {
        name: {"type": "counter", "series": [{"labels": {}, "stats": {"total": value, "max": value}}]}}}))
    return d


def test_a_load_whose_engine_lost_written_pages_raises_a_quality_alert(tmp_path):
    """The cache's guard (resin:cache_live_block_copies_total) nonzero in a load's server metrics: a quality alert in
    the run's alerts; zero, absent, or an older engine without the counter: none."""
    lost = _server_metrics(tmp_path / "lost", fr.LIVE_BLOCK_COPIES, 3.0)
    assert fr.live_block_copies(lost) == 3.0
    alert = fr.live_block_alert({"named_setting": {"name": "release-farfa-fsl-tier"}, "conc": 8}, 3.0)
    assert alert["kind"] == "quality_alert" and "release-farfa-fsl-tier at 8 users" in alert["summary"]
    assert fr.live_block_copies(_server_metrics(tmp_path / "zero", fr.LIVE_BLOCK_COPIES, 0.0)) == 0.0
    assert fr.live_block_copies(_server_metrics(tmp_path / "old", "resin:prompt_tokens", 5.0)) is None
    assert fr.live_block_copies(tmp_path / "missing") is None and fr.live_block_copies(None) is None


def test_the_runner_records_the_alert_after_the_load(tmp_path, monkeypatch):
    recs = []
    monkeypatch.setattr(fr.ledger, "append", lambda rid, stream, rec: recs.append((stream, rec)))
    lost = _server_metrics(tmp_path, fr.LIVE_BLOCK_COPIES, 2.0)
    monkeypatch.setattr(fr, "live_block_copies", lambda artifacts: 2.0 if artifacts else None)
    ink = {"model": "thinkingmachines/Inkling-2-Mini", "revision": "ed40e7da625f594fc9c4990f5f66be24873c22d7",
           "hardware": {"gpu": "H200", "count": 1}, "workload": {"kind": "agentx", "mode": "official", "conc": [16]}}
    try:
        fr.run("x", ink, "resin", "fixed", [16], job_fn=lambda rid, j: {
            "app_id": "ap-1", "artifacts_dir": str(lost),
            "points": [{"conc": 16, "tput_per_gpu": 1.0, "valid": True}]}, log=lambda *a: None)
    except Exception:  # noqa: BLE001 - only the records matter here
        pass
    kinds = [(s, r["kind"]) for s, r in recs]
    assert ("benchmark", "load_done") in kinds
    assert ("alerts", "quality_alert") in kinds
    done = next(r for s, r in recs if r["kind"] == "load_done")
    assert done["live_block_copies"] == 2.0 and done["measured"] == "not measured" and done["counted"] is False
    assert all(p["valid"] is False and "lost" in p["invalid_reason"] for p in done["points"])
