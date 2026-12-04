"""Our engine's side of the fixed benchmark (docs/benchmark_fixed.md): the resin job is held to the file before any
GPU, every standard-mode load runs on a server started for it (InferenceX run.py:79-87), and the command each load
really ran is checked again afterwards, by the same code as the reference's."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from arc import fixed_benchmark as fb
from arc.spec import RunSpec
from infra.launcher import job

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))
import loadgen  # noqa: E402

ARGV = dict(url="http://x", model="m", tokenizer="t", out_dir="/o", metrics_url="http://x/metrics")


def _spec(**wl):
    return RunSpec(model="thinkingmachines/Inkling-2-Mini", hardware={"gpu": "H200", "count": 1},
                   workload={"kind": "agentx", "mode": "official", "conc": [16, 1, 64], **wl})


class _Proc:
    def __init__(self, n):
        self.n, self.stopped = n, False

    def poll(self):
        return None


class _Starts:
    """A stand-in engine: counts its starts and stops, and can be told to fail the next start."""

    def __init__(self):
        self.started, self.stopped, self.fail = [], [], False

    def start(self, n):
        if self.fail:
            raise RuntimeError("the restarted worker: did not serve")
        self.started.append(n)
        return _Proc(n), 1.0

    def stop(self, proc):
        self.stopped.append(proc.n)


def _server(s: _Starts) -> loadgen.Server:
    srv = loadgen.Server(s.start, s.stop, "http://h/health", ["http://h/health"], None, log=lambda *_: None)
    srv.proc, srv.ready_s = _Proc("first"), 100.0  # the start that ran the checks
    return srv


def test_each_standard_load_gets_its_own_server_start():
    s, ran = _Starts(), []
    srv = _server(s)
    assert loadgen.each_load(srv, [16, 1, 64], True, ran.append) is None
    assert ran == [16, 1, 64]
    assert s.started == ["fresh-c16", "fresh-c1", "fresh-c64"]  # one start per load, after the checks' start
    assert s.stopped == ["first", "fresh-c16", "fresh-c1"]  # each load's server stopped before the next starts
    assert srv.restarts == 0 and [f["label"] for f in srv.fresh_starts] == s.started  # not crash restarts


def test_other_modes_keep_one_server_for_their_loads():
    s, ran = _Starts(), []
    assert loadgen.each_load(_server(s), [1, 8], False, ran.append) is None
    assert ran == [1, 8] and s.started == [] and s.stopped == []


def test_a_load_whose_fresh_server_did_not_start_does_not_run():
    s, ran = _Starts(), []
    srv = _server(s)
    loadgen.each_load(srv, [16], True, ran.append)
    s.fail = True
    why = loadgen.each_load(srv, [1, 64], True, ran.append)
    assert ran == [16] and why.startswith("c1: the fresh server for this load did not start")


def test_the_resin_job_is_refused_before_anything_is_started(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("reached past the lock")
    monkeypatch.setattr(job, "_model_meta", boom)
    monkeypatch.setattr(job, "_env", boom)
    res = job.job_resin("r", _spec(), {"conc": [16], "duration_s": 1200, "timeout_s": 60})
    assert res["refused"] is True and "measured time" in res["error"]
    res = job.job_resin("r", _spec(), {"conc": [3], "timeout_s": 60})
    assert res["refused"] is True and "loads" in res["error"]
    res = job.job_resin("r", _spec(mode="fast"), {"conc": [16], "benchmark": "fixed", "timeout_s": 60})
    assert res["refused"] is True and "mode" in res["error"]


def test_the_resin_job_may_run_several_loads_because_it_starts_each_fresh():
    assert job._fixed_lock(_spec(), [16, 1, 64], 3600, None, fresh_per_load=True) is None
    assert "one load per server" in job._fixed_lock(_spec(), [16, 1, 64], 3600, None)  # the reference's job: one


def test_what_the_lock_holds():
    assert job._resin_locked(_spec(), {}, [16, 1, 64])
    assert job._resin_locked(_spec(mode="fast"), {"benchmark": "v0"}, [16])  # a named benchmark, then refused
    assert not job._resin_locked(_spec(mode="fast"), {}, [1, 8])  # never shown as the fixed benchmark
    assert not job._resin_locked(_spec(), {}, [])  # fidelity or profile only: no load
    assert not job._resin_locked(_spec(), {"search": {"rep": 0}}, [16])  # a config-search point


def test_the_resin_jobs_commands_are_checked_by_the_same_code():
    res = {"points": [{"conc": 16, "argv": fb.argv(conc=16, **ARGV)[1:]},
                      {"conc": 1, "argv": [*fb.argv(conc=1, **ARGV)[1:], "--unsafe-override"]}]}
    job._check_fixed(res, None)
    assert res["benchmark"] == "fixed" and res["points"][0]["fixed_benchmark"] is True
    assert res["points"][1]["fixed_benchmark"] is False and "unsafe" in res["error"]


@pytest.mark.parametrize("mode,params,starts", [
    ("official", {}, 3), ("official", {"search": {"rep": 0}, "duration_s": 600}, 0), ("fast", {}, 0),
    ("official", {"conc": []}, 0)])
def test_the_job_time_counts_a_start_per_fixed_benchmark_load(monkeypatch, mode, params, starts):
    from arc import orchestrator as orch
    o = orch.Orchestrator.__new__(orch.Orchestrator)
    o.spec = _spec(mode=mode)
    monkeypatch.setattr(o, "load_allowance", lambda job, secs, prefix_cache=True, conc=None: (10.0, "x"), raising=False)
    monkeypatch.setattr(o, "result", lambda phase: None, raising=False)
    conc = o.spec.workload.conc if params.get("conc") is None else params["conc"]
    secs = int(params.get("duration_s") or o.spec.workload.duration)
    base = orch.JOB_MIN["resin"] + len(conc) * (secs / 60 + 10.0)
    assert o.job_minutes("resin", params) == pytest.approx(base + starts * orch.FRESH_START_MIN)
    monkeypatch.setattr(o, "result", lambda phase: {"ready_s": 120.0} if phase == "engine" else None, raising=False)
    assert o.job_minutes("resin", params) == pytest.approx(base + starts * 1.5 * 2.0)  # 1.5 x this run's own start
    assert o.job_minutes("agentx", {"conc": [16], "duration_s": secs}) == orch.JOB_MIN["agentx"] + secs / 60 + 10.0


def test_the_resin_job_asks_the_engine_for_a_fresh_server_per_load_only_under_the_lock(monkeypatch, tmp_path):
    from arc.tests.test_engine_layout import _job
    seen, res, _ = _job(monkeypatch, tmp_path / "a", None, more={"conc": [16, 1], "duration_s": 3600},
                        workload={"mode": "official"})
    assert not res.get("error") and seen["kwargs"]["fresh_per_load"] is True and seen["args"][6] == [16, 1]
    seen, res, _ = _job(monkeypatch, tmp_path / "b", None)  # fast mode, 60 s: one server, never the benchmark
    assert seen["kwargs"]["fresh_per_load"] is False and "benchmark" not in res


def test_loads_that_shared_a_server_are_not_the_fixed_benchmark(monkeypatch, tmp_path):
    pts = [{"conc": 16, "argv": fb.argv(conc=16, **ARGV)[1:]}]
    _, res, _ = _job_out(monkeypatch, tmp_path / "a", {"points": pts, "fresh_per_load": True})
    assert not res.get("error") and res["points"][0]["fixed_benchmark"] is True
    _, res, _ = _job_out(monkeypatch, tmp_path / "b", {"points": [dict(pts[0])]})  # an engine that did not restart
    assert "fresh server" in res["error"]


def _job_out(monkeypatch, tmp_path, out):
    from arc.tests.test_engine_layout import _job
    monkeypatch.setattr(job, "_recompute_points", lambda *a: None)  # the stand-in points have no harness files
    return _job(monkeypatch, tmp_path, None, more={"conc": [16], "duration_s": 3600}, workload={"mode": "official"},
                out=out)


# ---- forced acceptance: the per-model row of the file is the lock's input -----------------------------------------------
DS = "deepseek-ai/DeepSeek-V4.1-Flash"
INK = "thinkingmachines/Inkling-2-Mini"


def _ds(**wl):
    return RunSpec(model=DS, hardware={"gpu": "H200", "count": 4}, workload={"kind": "agentx", "mode": "official",
                                                                             "conc": [16], **wl})


def test_the_per_model_row_names_the_forced_length_and_the_draft_width():
    assert fb.per_model(DS) == {"draft_tokens": 5, "forced_al": 3.51}
    assert fb.per_model(INK) == {"draft_tokens": 7, "forced_al": None}  # no golden curve names it: real acceptance
    assert fb.forced_al(DS, "fixed") == fb.forced_al(DS, None) == 3.51 and fb.forced_al(DS, "v0") is None
    edited = fb.FILE.read_text().replace("Speed runs force 3.51 accepted", "Speed runs force 4.07 accepted")
    assert fb.per_model(DS, edited)["forced_al"] == 4.07  # the file, not a constant, is what the lock reads


def test_the_files_length_is_the_golden_files():
    """The row's 3.51 is the golden file's 5-draft-token, thinking-on value, and InferenceX's generator runs thinking on."""
    from arc.gpu_lease import ROOT as HOME
    infx = HOME / "third_party" / "InferenceX" / "inferencex-e2e" / "infx"
    gold = infx / "golden_al_distribution" / "deepseek-v4.1-flash__dspark__native__probabilistic-block.yaml"
    if not gold.is_file():
        pytest.skip("third_party/InferenceX is not in this checkout")
    lines = gold.read_text().splitlines()
    assert lines[17].strip() == "thinking_on:" and lines[22].strip() == "5: 3.51" and lines[16].strip() == "5: 4.07"
    assert 'THINKING_MODE = "thinking_on"' in (infx / "srt_slurm" / "generate.py").read_text().splitlines()[41]
    src = (infx / "srt_slurm" / "synthetic_acceptance.py").read_text().splitlines()
    assert src[255].startswith("def is_synthetic") and "synthetic_acceptance_length=worker_al" in src[322]


def test_our_engines_forced_length_is_checked():
    assert fb.check_forced(DS, "fixed", 3.51) == [] and fb.check_forced(DS, "v0", None) == []
    assert "forces 3.51" in fb.check_forced(DS, "fixed", 4.07)[0] and "forces 3.51" in fb.check_forced(DS, None, None)[0]
    assert "for real" in fb.check_forced(DS, "v0", 3.51)[0] and "for real" in fb.check_forced(INK, "fixed", 3.51)[0]


def test_the_references_forced_length_is_checked_as_infx_sets_it():
    import json
    args = fb.reference_server(DS, 16, "fixed")["serve_args"]
    assert fb.check_serve_args(DS, "fixed", args) == []
    assert fb.check_serve_args(DS, "v0", fb.reference_server(DS, 16, "v0")["serve_args"]) == []
    i = args.index("--speculative-config")

    def with_(**kw):
        return [*args[:i + 1], json.dumps({**json.loads(args[i + 1]), **kw}), *args[i + 2:]]
    assert "synthetic" in fb.check_serve_args(DS, "fixed", with_(rejection_sample_method="block"))[0]
    assert "4.07" in fb.check_serve_args(DS, "fixed", with_(synthetic_acceptance_length=4.07))[0]
    assert "adaptive" in fb.check_serve_args(DS, "fixed", with_(enable_adaptive_verification=True))[0]
    assert "3 draft tokens" in fb.check_serve_args(DS, "fixed", with_(num_speculative_tokens=3))[0]
    assert fb.check_serve_args(DS, "fixed", None)  # no speculative config at all
    assert "for real" in fb.check_serve_args(DS, "v0", args)[0]
    assert fb.check_serve_args(INK, "fixed", ["--speculative-config", '{"method":"dspark","num_speculative_tokens":7}']) == []


def _boom(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("reached past the lock")
    monkeypatch.setattr(job, "_model_meta", boom)
    monkeypatch.setattr(job, "_env", boom)


def test_a_deepseek_job_of_either_engine_that_does_not_force_351_is_refused_before_anything(monkeypatch):
    _boom(monkeypatch)
    for p in ({"synthetic_al": 4.07}, {"synthetic_al": None}):
        res = job.job_resin("r", _ds(), {"conc": [16], "timeout_s": 60, **p})
        assert res["refused"] is True and "forces 3.51" in res["error"], p
    res = job.job_resin("r", _ds(), {"conc": [16], "timeout_s": 60, "benchmark": "v0", "synthetic_al": 3.51})
    assert res["refused"] is True and "for real" in res["error"]
    for args in (None, fb.reference_server(DS, 16, "v0")["serve_args"]):
        res = job.job_agentx("r", _ds(), {"conc": [16], "timeout_s": 60, "ref_serve_args": args})
        assert res["refused"] is True and "3.51" in res["error"]
    with pytest.raises(AssertionError, match="past the lock"):  # the recipe's forced 3.51 passes the lock
        job.job_agentx("r", _ds(), {"conc": [16], "timeout_s": 60,
                                    "ref_serve_args": fb.reference_server(DS, 16, "fixed")["serve_args"]})
    with pytest.raises(AssertionError, match="past the lock"):  # left unsaid, our engine takes 3.51 from the file
        job.job_resin("r", _ds(), {"conc": [16], "timeout_s": 60})


def _forced_job(monkeypatch, tmp_path, out, **p):
    """job_resin up to the Modal call on a model whose row (patched here) forces 3.51 with 5 draft tokens."""
    from arc.tests.test_engine_layout import _job
    real = fb.per_model
    monkeypatch.setattr(fb, "per_model", lambda m, t=None: {"draft_tokens": 5, "forced_al": 3.51}
                        if m == "openai/gpt-oss-120b" else real(m, t))
    monkeypatch.setattr(job, "_recompute_points", lambda *a: None)
    return _job(monkeypatch, tmp_path, None, more={"conc": [16], "duration_s": 3600, **p},
                workload={"mode": "official"}, out=out)


def test_the_fixed_engine_job_forces_the_length_for_its_loads_with_the_gates_checks(monkeypatch, tmp_path):
    seen, res, _ = _forced_job(monkeypatch, tmp_path / "a", {"synthetic_al": 3.51, "engine_config": {"draft_tokens": 5}})
    assert seen["args"][12]["synthetic_al"] == 3.51 and not res.get("error")  # no skip_accuracy: the checks run for real
    _, res, _ = _forced_job(monkeypatch, tmp_path / "b", {"synthetic_al": 3.51, "engine_config": {"draft_tokens": 7}})
    assert "drafted 7 tokens" in res["error"]
    _, res, _ = _forced_job(monkeypatch, tmp_path / "c", {"synthetic_al": None, "engine_config": {"draft_tokens": 5}})
    assert "forced None" in res["error"]


@pytest.mark.parametrize("model,mode,benchmark,want", [
    (DS, "official", "fixed", {"benchmark": "fixed", "synthetic_al": 3.51}),
    (DS, "official", "v0", {"benchmark": "v0", "synthetic_al": None}),
    (INK, "official", "fixed", {"benchmark": "fixed", "synthetic_al": None}),
    (DS, "fast", "fixed", {})])
def test_the_engine_phase_passes_the_files_forced_length(monkeypatch, model, mode, benchmark, want):
    from arc import orchestrator as orch
    o = orch.Orchestrator.__new__(orch.Orchestrator)
    o.spec = RunSpec(model=model, hardware={"gpu": "H200", "count": 4 if model == DS else 1},
                     workload={"kind": "agentx", "mode": mode, "conc": [16]})
    o.rid, got = "r", {}
    monkeypatch.setattr(o, "result", lambda phase: None, raising=False)
    monkeypatch.setattr(o, "job", lambda name, params, tag: got.update(params) or {}, raising=False)
    monkeypatch.setattr(orch.steering, "deployed_plan", lambda rid: None)
    o.engine_job(Path("/src"), "engine", False, benchmark=benchmark)
    assert {k: got[k] for k in ("benchmark", "synthetic_al") if k in got} == want


def test_the_budget_refusal_names_the_per_load_starts(monkeypatch):
    from arc import orchestrator as orch
    o = orch.Orchestrator.__new__(orch.Orchestrator)
    o.spec, o.price_h = _spec(), 10.0
    monkeypatch.setattr(o, "load_allowance", lambda job, secs, prefix_cache=True, conc=None: (10.0, "x"), raising=False)
    monkeypatch.setattr(o, "result", lambda phase: None, raising=False)
    monkeypatch.setattr(o, "spent", lambda: o.spec.budget_usd, raising=False)
    with pytest.raises(orch.Halt) as e:
        o.must_fit("resin", {})
    assert f"plus {orch.FRESH_START_MIN} each for its own engine start (an assumption" in str(e.value)
    with pytest.raises(orch.Halt) as e:
        o.must_fit("resin", {"search": {"rep": 0}})
    assert "engine start" not in str(e.value)
