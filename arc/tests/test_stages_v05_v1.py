"""Stages v0.5 and v1 run by the app (docs/inkling_v05_v1.md): each stage's phases, the profile plan from the engine's own
setting, v0.5's bound for each scenario's shape, and the profile phase driving its jobs from saved params, with a stand-in
job (no GPU, no Modal)."""
import json
from pathlib import Path

import pytest

from arc import orchestrator as O
from arc.planner import parallelism as P
from arc.planner import scenario_bounds as SB
from arc.spec import PHASES, RunSpec

INKLING = "thinkingmachines/Inkling-2-Mini"


def bare(tmp_path: Path, stage: str = "v1", conc=(16,)) -> O.Orchestrator:
    o = O.Orchestrator.__new__(O.Orchestrator)
    o.spec = RunSpec(model=INKLING, hardware={"gpu": "H200", "count": 1}, stage=stage,
                     workload={"kind": "agentx", "mode": "official", "conc": list(conc)})
    o.dir = tmp_path / "runs" / "r1"
    o.dir.mkdir(parents=True)
    o.recs = []
    o.rec = lambda stream, kind, **kw: o.recs.append({"stream": stream, "kind": kind, **kw}) or "sha"
    o.read = lambda stream: [r for r in o.recs if r["stream"] == stream]
    return o


def test_each_stage_runs_its_own_phases_and_a_full_run_leaves_out_the_profile(tmp_path):
    want = {"v0": ["feasibility", "weights", "reference", "calibration", "engine", "report"], "v0.5": ["plan", "feasibility", "hardware", "report"],
            "v1": ["plan", "feasibility", "weights", "hardware", "profile", "report"]}
    for stage, phases in want.items():
        o = bare(tmp_path / stage, stage)
        assert [n for n in PHASES if not o.stage_skips(n)] == phases, stage
        assert "not part of stage" in o.stage_skips("loop")
    o = bare(tmp_path / "full", "full")
    assert [n for n in PHASES if o.stage_skips(n)] == ["profile"]
    assert bare(tmp_path / "v0r", "v0").stage_skips("reference", unsupported=True) is None  # a port's gate needs it


def test_the_profile_plan_is_the_engines_own_setting_with_the_workloads_load(tmp_path):
    p = bare(tmp_path).profile_plan()
    assert p["setting"] == "release" and p["chunk"] == 8192 and p["max_batch"] == 32 and p["context"] == 1_048_576
    assert p["topology"]["attn_dp"] == p["topology"]["cp"] == p["topology"]["ep"] == 1
    ids = {s["id"]: s for s in p["scenarios"]}
    assert ids["D3-16"]["batch"] == 16 and ids["D3"]["batch"] == 32 and ids["D4"]["prompt_tokens"] == 100_000
    assert [j["tag"] for j in p["jobs"]] == ["A", "B", "C", "D-nsys", "D-ncu-metrics", "P-ncu-metrics", "D-ncu-tensor"]
    assert p["held"] == []
    assert bare(tmp_path / "one", conc=(1, 32, 64)).profile_plan()["loads"] == []  # only loads between 1 and the max


def test_v05_bounds_each_scenario_by_its_own_step_shape(tmp_path):
    p = bare(tmp_path).profile_plan()
    rows = {r["id"]: r for r in SB.table(INKLING, "H200", 1, p["topology"], p["scenarios"], p["chunk"])}
    w, mach = P.work(INKLING), P.MACHINES["h200x1"]
    hw = P.hardware(mach)
    assert rows["D1"]["bound"]["bound_ms"] == P.one_step(w, P.Split(1, 1, 1, 1, 1), mach, hw, users=1, ctx=512)["bound_ms"]
    p2 = [x["bound_ms"] for x in rows["P2"]["bound"]["shapes"]]
    assert [x["step_index"] for x in rows["P2"]["bound"]["shapes"]] == [2, 6, 10]  # 13 steps of 8,192, not 25 of 4,096
    assert p2 == sorted(p2) and rows["P2"]["bound"]["binds"] == "compute"
    assert rows["D1"]["bound"]["binds"] == "memory" and rows["D3-16"]["bound"]["bound_ms"] > rows["D1"]["bound"]["bound_ms"]
    assert rows["Q1"]["bound"] is None and rows["Q1"]["why_none"]
    m1 = rows["M1"]["bound"]["shapes"]
    assert m1[0]["rows"] == 8192 and "rows" not in m1[-1]  # the read's chunk steps, then plain decode steps


def _record(folder: Path, sid: str, kind: str, batch: int, prompt: int, step_ms, busy: float, groups: dict, fam: dict, **w):
    folder.mkdir(parents=True, exist_ok=True)
    win = {"k": 0, "what": kind, "steps": 40, "step_ms": step_ms, **w,
           "recorded": {"ranks": [{"rank": 0, "kernels": 1000, "busy_ms": busy, "kernel_sum_ms": sum(groups.values()),
                                   "gap_ms": 0.3, "kernels_per_step": 600, "coverage": 0.99, "coverage_failures": [],
                                   "ms_per_step": groups, "family_of": fam}]}}
    (folder / f"{sid}.json").write_text(json.dumps({"scenario": {"id": sid, "kind": kind, "batch": batch,
                                                                 "prompt_tokens": prompt}, "windows": [win]}))


def test_the_profile_phase_runs_its_jobs_from_saved_params_and_sets_each_scenario_beside_its_bound(tmp_path):
    o = bare(tmp_path)
    (o.dir / "artifacts").mkdir()
    (o.dir / "artifacts" / "parallelism.json").write_text("{}")
    asked = []

    def job(name, params, tag, gpu=True):
        asked.append((name, tag, params))
        if tag == "A":
            _record(o.dir / "profile" / "A", "D1", "decode", 1, 512, [8.0, 8.2, 8.1], 7.9,
                    {"MoE experts (Humming)": 3.0, "other matmuls (nvjet/cublas)": 2.2, "small glue": 2.4},
                    {"MoE experts (Humming)": "memory", "other matmuls (nvjet/cublas)": "memory", "small glue": "none"})
            _record(o.dir / "profile" / "A", "D4", "decode", 32, 100_000, [40.0], 39.0, {"attention": 20.0},
                    {"attention": "memory"})
            d4 = json.loads((o.dir / "profile" / "A" / "D4.json").read_text())
            d4["batch_on_this_replica"] = {"asked": 32, "ran": 19, "why": "the free cache holds 19 of 32"}
            (o.dir / "profile" / "A" / "D4.json").write_text(json.dumps(d4))
            return {"records": ["D1.json", "D4.json", "job_result.json"], "app_id": "ap-1"}
        if tag == "B":
            _record(o.dir / "profile" / "B", "P2", "prefill", 1, 100_000, [400.0], 395.0, {"attention": 200.0},
                    {"attention": "memory"}, step_index=6)
            return {"records": ["P2.json"], "app_id": "ap-2"}
        return {"error": "worker ended in state 'capturing' without a result", "app_id": "ap-3"}

    o.job = job
    res, text = o.p_profile()
    assert [a[1] for a in asked] == ["A", "B", "C"]  # C left no record: the next job would start the same engine
    assert all(a[0] == "profile" and a[2]["setting"] == "release" and a[2]["loads"] == [16] for a in asked)
    assert all(a[2]["prompts"] == "agentx" for a in asked)  # an AgentX workload profiles the benchmark's own requests
    assert asked[0][2]["roofline"] is None  # the job's own limits would hold a prompt step to a whole prompt's bound
    assert [a[2]["job_suffix"] for a in asked] == ["A", "B", "C"]
    assert "2 of 7 profile jobs left records" in text and "C left none" in text
    assert [r["kind"] for r in o.read("profile")].count("profile_job_planned") == 3  # each planned before it ran
    d = json.loads((o.dir / "artifacts" / "profile_summary.json").read_text())
    d1 = next(s for s in d["scenarios"] if s["scenario"] == "D1")["windows"][0]
    assert d1["driver_step_ms_median"] == 8.1 and d1["bound"]["bound_ms"] == pytest.approx(3.7038, abs=1e-3)
    assert d1["busy_over_bound"] == round(7.9 / d1["bound"]["bound_ms"], 2)
    rank = {r["row"].split(" ")[0]: r for r in d1["ranking"]}
    assert d1["ranking"][0]["row"].startswith("zero-bound") and rank["zero-bound"]["lost_ms"] == pytest.approx(2.4 + 0.3)
    assert rank["real"]["lost_ms"] == pytest.approx(5.2 - 3.7038, abs=1e-3) and rank["messages"]["lost_ms"] == 0
    d4 = next(s for s in d["scenarios"] if s["scenario"] == "D4")
    assert d4["batch_run"] == 19 and d4["windows"][0]["bound"]["shapes"][0]["users"] == 19  # the bound for what ran
    p2 = next(s for s in d["scenarios"] if s["scenario"] == "P2")["windows"][0]
    assert p2["bound"]["shapes"][0]["depth"] == 6 * 8192 and p2["bound"]["binds"] == "compute"
    o.read = lambda stream: [r for r in o.recs if r["stream"] == stream]
    text = "\n".join(o._report_v1())
    assert "| D1 | A | 1 |" in text and "8.10 ms" in text and "Job C" in text and "capturing" in text



def test_a_profile_phase_whose_first_job_leaves_nothing_fails(tmp_path):
    o = bare(tmp_path)
    o.job = lambda name, params, tag, gpu=True: {"error": "no GPU", "records": []}
    with pytest.raises(RuntimeError, match="no profile job left a record"):
        o.p_profile()


def test_the_plan_phase_of_v05_and_v1_writes_each_scenarios_bound_before_any_measurement(tmp_path):
    o = bare(tmp_path, "v0.5")
    res, text = o.scenario_bounds()
    d = json.loads((o.dir / "artifacts" / "scenario_bounds.json").read_text())
    assert {r["id"] for r in d["rows"]} >= {"D1", "D2", "D3", "D3-16", "D4", "P1", "P2", "P3", "M1", "Q1", "T1"}
    rec = [r for r in o.recs if r["kind"] == "scenario_bounds_predicted"][0]
    assert rec["stream"] == "plan" and rec["file"] == "artifacts/scenario_bounds.json" and "D1 3.7038 ms" in rec["summary"]
    src = Path(O.__file__).read_text()
    body = src[src.index("    def p_plan(self)"):]
    body = body[: body.index("\n    def ", 10)]
    assert "self.scenario_bounds()" in body and '("v0.5", "v1")' in body
    lines = "\n".join(o._report_v05())
    assert "| D1 | decode, 1 x 512 tokens | 3.704 ms | memory |" in lines


def test_a_runs_page_lists_the_phases_of_its_own_stage(tmp_path, monkeypatch):
    from arc import runs
    monkeypatch.setattr(runs, "RUNS", tmp_path)
    recs = {"r05": [], "rfull": [], "rv0": [{"kind": "phase_start", "phase": "reference"}]}
    monkeypatch.setattr(runs.ledger, "read", lambda rid, stream: recs[rid] if stream == "phases" else [])
    for rid, stage in (("r05", "v0.5"), ("rfull", "full"), ("rv0", "v0")):
        (tmp_path / rid).mkdir()
        (tmp_path / rid / "spec.json").write_text(json.dumps({"stage": stage}))
    assert runs.stage_phases("r05") == ["plan", "feasibility", "hardware", "report"]
    assert "profile" not in runs.stage_phases("rfull") and len(runs.stage_phases("rfull")) == len(PHASES) - 1
    assert runs.stage_phases("rv0") == ["feasibility", "weights", "reference", "calibration", "engine", "report"]  # v0 runs the reference and calibration on the benchmark


def test_feasibility_counts_a_looped_models_global_visits_not_every_layer():
    """Inkling-2-Mini's config (revision ed40e7da): 24 layers, 20 local (window 1,024), layers 6-17 visited 3 times: 8
    global visits keep every token, 40 local visits keep the window (it used to count all 24 layers as global)."""
    from arc import feasibility
    local = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22]
    cfg = {"model_type": "inkling2_loop", "text_config": {
        "model_type": "inkling2_loop_text", "num_hidden_layers": 24, "num_attention_heads": 24, "num_key_value_heads": 8,
        "head_dim": 128, "torch_dtype": "bfloat16", "local_layer_ids": local, "sliding_window_size": 1024,
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}}}
    kv = feasibility.kv_estimate(cfg)
    assert kv["per_token"] == 8 * 4096 and kv["per_seq_fixed"] == 40 * 1024 * 4096 and kv["method"].startswith("8 full")


def _d4_shapes(folder: Path, idle19: float, idle10: float, idle_p: float) -> list[str]:
    """The drill-down job's three records: D4 at 19 users, at 10, and at 19 holding half the prompt tokens."""
    out = []
    for sid, n, prompt, idle in (("D4@b19", 19, 100_000, idle19), ("D4@b10", 10, 100_000, idle10),
                                 ("D4@b19p50000", 19, 50_000, idle_p)):
        _record(folder, sid, "decode", n, prompt, [48.7 + idle] * 3, 48.7, {"x": 48.7}, {"x": "memory"})
        out.append(f"{sid}.json")
    return out


def test_a_window_with_the_gpu_idle_gets_followed_up_with_its_prediction_first(tmp_path):
    """D4 at 19 users: 71.7 ms steps with 48.7 ms of GPU work (measured, run inkling-2-mini-h200x1-1203-143709-2 job A).
    The phase schedules one engine start, host sampled, at three shapes (19 users, 10, 19 holding half the tokens),
    writes each shape's prediction before the job, and its verdict after."""
    o = bare(tmp_path)
    order = []

    def job(name, params, tag, gpu=True):
        order.append((tag, [r["kind"] for r in o.recs][-1]))
        if tag == "A":
            _record(o.dir / "profile" / "A", "D1", "decode", 1, 512, [8.8] * 3, 8.3, {"x": 8.3}, {"x": "memory"})
            _record(o.dir / "profile" / "A", "D4", "decode", 32, 100_000, [71.7] * 3, 48.7, {"x": 48.7}, {"x": "memory"})
            d4 = json.loads((o.dir / "profile" / "A" / "D4.json").read_text())
            d4["batch_on_this_replica"] = {"asked": 32, "ran": 19, "why": "fit"}
            (o.dir / "profile" / "A" / "D4.json").write_text(json.dumps(d4))
            return {"records": ["D1.json", "D4.json"]}
        if tag == "D4-drill":
            assert params["only"] == ["D4"] and params["host_sampling"] is True and params["steps"] == 10 and "tool" not in params
            assert params["shapes"] == {"D4": [{"batch": 19}, {"batch": 10}, {"batch": 19, "prompt_tokens": 50_000}]}
            assert "prompts" not in params  # the window followed up read plain text: like for like
            return {"records": _d4_shapes(o.dir / "profile" / tag, 22.0, 12.0, 21.0)}
        return {"records": [f"{tag}.json"]}

    o.job = job
    res, text = o.p_profile()
    tags = [t for t, _ in order]
    assert tags.count("D4-drill") == 1 and tags[-1] == "D4-drill" and "D1-drill" not in tags  # D1's host share is 6%
    assert all(kind == "profile_job_planned" for _, kind in order)  # each job's params and scenarios recorded before it
    planned = [r for r in o.recs if r["kind"] == "profile_followup_planned"]
    assert [p["scenario"] for p in planned] == ["D4@b19", "D4@b10", "D4@b19p50000"] and planned[0]["idle_ms"] == 23.0
    i_job = next(i for i, r in enumerate(o.recs) if r["kind"] == "profile_job_planned" and r["tag"] == "D4-drill")
    assert all(o.recs.index(p) < i_job for p in planned)  # every prediction is in the ledger before the job
    got = {r["scenario"]: r for r in o.recs if r["kind"] == "profile_followup_result"}
    assert got["D4@b19"]["verdict"] == "inside" and got["D4@b19"]["idle_ms"] == 22.0  # 23 +/- 25%
    assert got["D4@b10"]["ratio"] == 0.545 and got["D4@b10"]["verdict"] == "inside"  # 10/19 = 0.53 +/- 30%
    assert got["D4@b19p50000"]["verdict"] == "inside"  # 21/22 = 0.95: does not grow with the tokens held
    text = "\n".join(o._report_v1())
    assert "### Follow-ups the phase scheduled itself" in text and "| D4@b10 | D4-drill |" in text and "inside" in text


def test_idle_that_does_not_shrink_with_the_batch_proves_the_prediction_wrong(tmp_path):
    o = bare(tmp_path)
    w = lambda idle: [{"driver_step_ms_median": 38.0 + idle, "gpu_busy_ms": 38.0}]
    summary = {"scenarios": [{"job": "D4-drill", "scenario": "D4@b19", "batch_run": 19, "windows": w(22.0)},
                             {"job": "D4-drill", "scenario": "D4@b10", "batch_run": 10, "windows": w(20.0)},
                             {"job": "D4-drill", "scenario": "D4@b19p50000", "batch_run": 19, "windows": w(11.0)}]}
    half = {"tag": "D4-drill", "scenario": "D4@b10", "expect": {"relative_to": "D4@b19", "ratio": [0.37, 0.69], "wrong_above_ratio": 0.75}}
    tokens = {"tag": "D4-drill", "scenario": "D4@b19p50000", "expect": {"relative_to": "D4@b19", "ratio": [0.75, 1.25], "wrong_below_ratio": 0.65}}
    assert o.followup_verdict(half, summary)["verdict"] == "wrong"  # 20/22: it does not shrink with the requests
    assert o.followup_verdict(tokens, summary)["verdict"] == "wrong"  # 11/22: it shrinks with the tokens held


def test_a_run_can_follow_up_another_runs_profile_alone(tmp_path):
    """spec followup_of: the profile phase runs only the drill-downs the earlier run's measurements call for (Inkling run
    2's D4: 68.47 ms steps, 48.58 ms busy, 19 of 32 users), not its planned jobs again."""
    o = bare(tmp_path)
    prior = tmp_path / "earlier-run"
    (prior / "artifacts").mkdir(parents=True)
    (prior / "artifacts" / "profile_summary.json").write_text(json.dumps({"scenarios": [
        {"scenario": "D1", "job": "A", "kind": "decode", "batch": 1, "batch_run": 1, "prompt_tokens": 512, "prompts": "plain text",
         "windows": [{"driver_step_ms_median": 8.83, "gpu_busy_ms": 8.28}]},
        {"scenario": "D4", "job": "A", "kind": "decode", "batch": 32, "batch_run": 19, "prompt_tokens": 100_000, "prompts": "plain text",
         "windows": [{"driver_step_ms_median": 68.47, "gpu_busy_ms": 48.58}]}]}))
    o.spec = o.spec.model_copy(update={"followup_of": str(prior)})
    asked = []

    def job(name, params, tag, gpu=True):
        asked.append(tag)
        return {"records": _d4_shapes(o.dir / "profile" / tag, 19.0, 10.0, 18.0)}

    o.job = job
    res, text = o.p_profile()
    assert asked == ["D4-drill"]  # none of the planned jobs again
    planned = [r for r in o.recs if r["kind"] == "profile_followup_planned"]
    assert planned[0]["from_run"] == "earlier-run" and planned[0]["idle_ms"] == 19.89
    assert "the drill-downs of run earlier-run" in text and "D4@b10 inside" in text


def test_a_kernels_kind_comes_from_what_it_measurably_does():
    from arc import kernel_kinds as K
    ks = [{"name": "void humming<A>", "launches": 44, "duration_ns": 3.0e6, "dram_read_bytes": 10e9, "tensor_inst_hmma": 5e6},
          {"name": "_dequant_weight_kernel", "launches": 10, "duration_ns": 1.0e6, "dram_read_bytes": 4e9},  # big, no tensor
          {"name": "_fake_quant_kernel", "launches": 10, "duration_ns": 0.2e6, "dram_read_bytes": 1e5},
          {"name": "_conv", "launches": 96, "duration_ns": 0.24e6, "dram_read_bytes": 96 * 3e5},
          {"name": "ncclDevKernel_AllReduce", "launches": 40, "duration_ns": 1e6, "nvlink_tx_bytes": 1e6}]
    sites = {"void humming<A>": ["m/experts.py:run"], "_fake_quant_kernel": ["m/experts.py:run"]}
    d = K.classify(ks, 4.36e12, sites=sites, names_ms={"void humming<A>": 3.0, "_conv": 0.24, "_new": 0.1}, steps=1)
    kind = {r["name"]: r["kind"] for r in d["kernels"]}
    assert kind == {"void humming<A>": "tensor", "_dequant_weight_kernel": "streaming", "_fake_quant_kernel": "operand prep",
                    "_conv": "glue", "ncclDevKernel_AllReduce": "communication"}  # names play no part
    h = next(r for r in d["kernels"] if r["name"] == "void humming<A>")
    assert h["memory_floor_ms_per_step"] == round(10e9 / 4.36e12 * 1e3, 4) and h["efficiency"] == round(10e9 / 4.36e12 / 3e-3, 3)
    assert d["recorder_ms_by_kind"] == {"tensor": 3.0, "glue": 0.24, "not measured by ncu": 0.1}


def test_deepseeks_saved_recording_classifies_the_same_way(tmp_path):
    """The classification is the general piece: DeepSeek's own D1 recording (the profile phase's fixture) split again
    gives per-name times, which a kernels.json joins by name, with no model name in the code."""
    from arc import kernel_kinds as K
    from arc import profile_phase as PP
    fx = Path(PP.__file__).parent / "tests" / "fixtures" / "profile" / "deepseek_v41_d1_rank0.json.gz"
    sp = PP.split(PP.read_recording(fx), 79)
    names = sp["names_ms_per_step"]
    top = sorted(names, key=lambda n: -((names[n] or {}).get("ms") if isinstance(names[n], dict) else names[n]))[:2]
    rec = {"scenario": {"id": "D1"}, "windows": [{"recorded": {"ranks": [{"rank": 0, "names_ms_per_step": names}]}}]}
    (tmp_path / "D1.json").write_text(json.dumps(rec))
    (tmp_path / "kernels.json").write_text(json.dumps({"window_steps": [3], "kernels": [
        {"name": top[0], "launches": 3 * 260, "duration_ns": 3 * 5.0e6, "dram_read_bytes": 3 * 9e9, "tensor_inst_gmma": 1e6},
        {"name": top[1], "launches": 3 * 86, "duration_ns": 3 * 2.3e6, "dram_read_bytes": 3 * 4e9}]}))
    d = K.classify_record(str(tmp_path / "kernels.json"), str(tmp_path / "D1.json"), 4.36)
    assert d["names_from_record"] and d["recorder_ms_by_kind"]["tensor"] > 0
    assert set(d["recorder_ms_by_kind"]) <= {"tensor", "streaming", "glue", "not measured by ncu", "operand prep", "communication"}
    assert abs(sum(d["recorder_ms_by_kind"].values()) - sp["kernel_sum_ms"]) < 0.01  # every recorded ms lands in some kind


def test_a_mixed_scenarios_replies_are_its_batch_not_the_long_prompts_fit(tmp_path):
    """Run inkling-2-mini-h200x1-1203-143709-2, job C, M1: batch_on_this_replica {asked 1, ran 1} is the long prompt's."""
    o = bare(tmp_path)
    _record(o.dir / "profile" / "C", "M1", "mixed", 4, 100_000, [927.0], 805.6, {"x": 805.6}, {"x": "memory"})
    m1 = json.loads((o.dir / "profile" / "C" / "M1.json").read_text())
    m1["batch_on_this_replica"] = {"asked": 1, "ran": 1, "why": None}
    m1["windows"][0]["steps"] = 13
    (o.dir / "profile" / "C" / "M1.json").write_text(json.dumps(m1))
    d = o.profile_summary()
    w = d["scenarios"][0]["windows"][0]
    assert d["scenarios"][0]["batch_run"] == 4 and w["bound"]["shapes"][0]["users"] == 4 and len(w["bound"]["shapes"]) == 13


def test_a_ranking_by_measured_kinds_is_valid_and_unmeasured_kernels_are_never_zero_bound(tmp_path):
    o = bare(tmp_path)
    _record(o.dir / "profile" / "A", "D1", "decode", 1, 512, [8.8] * 3, 8.3, {"other": 8.3}, {})
    rec = json.loads((o.dir / "profile" / "A" / "D1.json").read_text())
    rk = rec["windows"][0]["recorded"]["ranks"][0]
    rk["coverage"] = 0.7  # the name groups don't know these kernels: that ranking is not valid
    rk["names_ms_per_step"] = {"humming<x>": {"ms": 3.3, "launches": 44}, "_rel_attention_kernel": {"ms": 0.4, "launches": 51},
                               "_conv": {"ms": 0.24, "launches": 96}, "_new_kernel": {"ms": 0.05, "launches": 1}}
    (o.dir / "profile" / "A" / "D1.json").write_text(json.dumps(rec))
    w = o.profile_summary()["scenarios"][0]["windows"][0]
    assert not w["ranking_valid"] and "name groups cover 70.0%" in w["ranking_invalid_why"]
    (o.dir / "profile" / "D-ncu-metrics").mkdir(parents=True)
    (o.dir / "profile" / "D-ncu-metrics" / "kernels.json").write_text(json.dumps({"window_steps": [3], "kernels": [
        {"name": "humming<x>", "launches": 132, "duration_ns": 9.9e6, "dram_read_bytes": 3e10, "tensor_inst_hmma": 1e6},
        {"name": "_rel_attention_kernel", "launches": 153, "duration_ns": 1.2e6, "dram_read_bytes": 1e9, "tensor_inst_hmma": 1e5},
        {"name": "_conv", "launches": 288, "duration_ns": 0.7e6, "dram_read_bytes": 288 * 1e5}]}))
    d = o.profile_summary()
    w = d["scenarios"][0]["windows"][0]
    assert d["kinds_from"] == ["profile/D-ncu-metrics/kernels.json"] and w["ranking_basis"].startswith("measured kinds")
    rank = {r["row"].split(" ")[0]: r for r in w["ranking"]}
    assert rank["real"]["measured_ms"] == pytest.approx(3.7) and rank["zero-bound"]["measured_ms"] == pytest.approx(0.24 + 0.3)
    assert w["not_measured_by_ncu_ms"] == pytest.approx(0.05) and w["ranking_valid"]  # 1.3% of kernel time unmeasured: under 2%


def test_a_setting_that_only_adds_a_runtime_switch_is_compared_on_the_same_engine(tmp_path, monkeypatch):
    """The lead (15:18): release and release-farloop at P2's depths in the same job, like for like."""
    from infra.launcher import named_settings
    real = named_settings.find

    def find(model, gpu, count):
        d = json.loads(json.dumps(real(model, gpu, count)))
        d["settings"]["release-farloop"] = {**d["settings"]["release"], "env": {"RESIN_INKLING_FAR_LOOP": "1"}}
        d["settings"]["bigger"] = {**d["settings"]["release"], "engine": {**d["settings"]["release"]["engine"], "chunk": 16384}}
        return d
    monkeypatch.setattr(named_settings, "find", find)
    o = bare(tmp_path)
    o.spec = o.spec.model_copy(update={"profile_compare": ["release-farloop"]})
    p = o.profile_plan()
    j = p["jobs"][-1]
    assert j["tag"] == "B-release-farloop" and j["only"] == ["P2"]
    assert j["variants"] == [{"suffix": "release-farloop", "env": {"RESIN_INKLING_FAR_LOOP": "1"}}]
    seen = []
    o.job = lambda name, params, tag, gpu=True: seen.append(params) or {"records": []}
    o._profile_job(p, j)
    assert seen[0]["variants"] == j["variants"] and seen[0]["only"] == ["P2"]
    o.spec = o.spec.model_copy(update={"profile_compare": ["bigger"]})
    with pytest.raises(O.Refused, match="more than environment switches"):
        o.profile_plan()


def test_a_resumed_profile_phase_keeps_the_jobs_that_left_records(tmp_path):
    o = bare(tmp_path)
    _record(o.dir / "profile" / "A", "D1", "decode", 1, 512, [8.8] * 3, 8.3, {"x": 8.3}, {"x": "memory"})
    o.recs.append({"stream": "profile", "kind": "profile_job_done", "tag": "A", "job": "A", "records": ["D1.json"], "app_id": "ap-1"})
    o.recs.append({"stream": "profile", "kind": "profile_job_done", "tag": "B", "job": "B", "records": [], "error": "stopped"})
    ran = []
    o.job = lambda name, params, tag, gpu=True: ran.append(tag) or {"records": [f"{tag}.json"]}
    o.p_profile()
    assert "A" not in ran and ran[:2] == ["B", "C"]  # A kept; B left nothing before, so it runs
    assert any(r["kind"] == "profile_job_kept" and r["tag"] == "A" for r in o.recs)


def test_a_held_run_asks_for_no_gpu_until_released_and_a_stop_ends_the_hold(tmp_path, monkeypatch):
    from arc import runs
    o = bare(tmp_path)
    o.poll, o.current = 0, "profile"
    o.recs.append({"stream": "control", "kind": "hold_requested", "by": "lead", "why": "launch-critical benchmark runs"})
    polls = []

    def stop_requested():
        polls.append(1)
        if len(polls) == 3:  # released after a few polls
            o.recs.append({"stream": "control", "kind": "hold_released", "by": "lead", "why": "go"})
        return False
    o.stop_requested = stop_requested
    o.wait_while_held("profile", "D-ncu-tensor")
    waits = [r for r in o.recs if r["kind"] == "phase_waiting"]
    assert waits[0]["held"] is True and "held by lead before profile job D-ncu-tensor" in waits[0]["summary"]
    assert waits[-1]["held"] is False and len(polls) == 3
    o.recs.append({"stream": "control", "kind": "hold_requested", "by": "lead", "why": "again"})
    o.stop_requested = lambda: True
    with pytest.raises(O.Halt):
        o.wait_while_held("profile", "D4-host")
    ctl = [{"kind": "hold_requested"}, {"kind": "hold_released"}, {"kind": "hold_requested", "why": "x"}]
    assert runs.hold_in_force(ctl)["why"] == "x" and runs.hold_in_force(ctl[:2]) is None
    with pytest.raises(ValueError):
        runs.request_hold("r", " ")
    src = Path(O.__file__).read_text()
    body = src[src.index("    def _job_once("):]
    assert body.index("self.wait_while_held(name, tag)") < body.index("low_priority_lease(")  # before any GPU want
    lines = runs.interventions([{"kind": "hold_requested", "t": "2026-12-03T15:50:00", "summary": "hold requested by lead: x"}])
    assert "hold_requested" in lines[0]  # an operator act after launch is listed as one


def test_kernel_names_join_across_tools_and_instantiations():
    """Measured: the recorder writes 'Shape<0u, 2304u>' and 'false', ncu 'Shape<0, 2304>' and '0'; a 32-user step runs
    Humming tiles (Shape<24u,...>) that ncu's 1-user window never ran (run inkling-2-mini-h200x1-1203-151156)."""
    from arc import kernel_kinds as K
    ncu = {"void humming<MmaOpClass, Shape<0, 2304, 2304>, Shape<8, 256, 64>>(Params)": "tensor",
           "void cublasLt::splitKreduce_kernel<32, 16, int, float, 0, 1>(cublasLt::P)": "glue", "_conv": "glue",
           "void mix<1>(x)": "tensor", "void mix<2>(x)": "glue"}
    look = K.kinds_by_name(ncu)
    assert look("void humming<MmaOpClass, Shape<0u, 2304u, 2304u>, Shape<8u, 256u, 64u>>(Params)") == ("tensor", "measured")
    assert look("void cublasLt::splitKreduce_kernel<32, 16, int, float, false, true>(cublasLt::P)") == ("glue", "measured")
    assert look("void humming<MmaOpClass, Shape<0u, 2304u, 2304u>, Shape<24u, 256u, 64u>>(Params)") == (
        "tensor", "same function, another instantiation")
    assert look("void mix<3>(x)") == (None, None)  # its instantiations disagree: not guessed
    assert look("_never_seen") == (None, None)


def test_ncu_jobs_count_by_their_kernels_and_the_prompt_job_measures_what_is_missing(tmp_path):
    """Run inkling-2-mini-h200x1-1203-151156: D-ncu-metrics wrote kernels.json but no scenario record, and the phase stopped."""
    o = bare(tmp_path)
    p = o.profile_plan()
    tags = [j["tag"] for j in p["jobs"]]
    assert tags[-3:-1] == ["D-ncu-metrics", "P-ncu-metrics"] and p["jobs"][-3]["steps"] == 1
    asked = {}

    def job(name, params, tag, gpu=True):
        asked[tag] = params
        d = o.dir / "profile" / tag
        if tag == "B":
            _record(d, "P2", "prefill", 1, 100_000, [583.0], 571.0, {"x": 571.0}, {"x": "memory"}, step_index=2)
            rec = json.loads((d / "P2.json").read_text())
            rec["windows"][0]["recorded"]["ranks"][0]["names_ms_per_step"] = {
                "void humming<A, Shape<8u>>(P)": {"ms": 100.0}, "_prefill_attn": {"ms": 300.0}, "(rest)": {"ms": 1.0}}
            (d / "P2.json").write_text(json.dumps(rec))
            return {"records": ["P2.json"]}
        if tag == "D-ncu-metrics":
            d.mkdir(parents=True)
            (d / "kernels.json").write_text(json.dumps({"kernels": [
                {"name": "void humming<A, Shape<8>>(P)", "launches": 44, "duration_ns": 3e6, "tensor_inst_hmma": 1}]}))
            return {"records": []}  # ncu ended the window: no scenario record
        return {"records": [f"{tag}.json"]}
    o.job = job
    res, text = o.p_profile()
    assert "D-ncu-metrics" in [r["tag"] for r in res["jobs"] if r["records"] == ["kernels.json"]]
    assert asked["P-ncu-metrics"]["ncu_kernels"] == "regex:_prefill_attn" and asked["P-ncu-metrics"]["only"] == ["P2"]
    assert asked["P-ncu-metrics"]["windows"] == {"P2": 1}  # one prompt-reading step under ncu, not P2's three


def test_kernel_names_join_across_pytorchs_inline_and_anonymous_namespaces():
    """Inkling v1 run 3: the recorder's `at::native::...` and `(anonymous namespace)::` against ncu's `at::...` and
    `<unnamed>::` (P2's elementwise kernels, 37 ms of a 1,269 ms step, stayed unmeasured)."""
    from arc import kernel_kinds as K
    ncu = {"void at::vectorized_elementwise_kernel<4, at::BinaryFunctor<float, float, float, binary_internal::MulFunctor<float>>, "
           "std::array<char *, 3>, 0>(int, T2, T3)": "memory",
           "void at::<unnamed>::CatArrayBatchedCopy_vectorized<at::<unnamed>::OpaqueType<2>, unsigned int, 3, 128, 1, 16, 8>"
           "(char *, at::<unnamed>::CatArrInputTensorMetadata<T1, T2, T3, T4>, T5, int, unsigned int)": "memory"}
    look = K.kinds_by_name(ncu)
    assert look("void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, float, "
                "at::native::binary_internal::MulFunctor<float> >, std::array<char*, 3ul>, 0>(int, T2, T3)")[0] == "memory"
    assert look("void at::native::(anonymous namespace)::CatArrayBatchedCopy_vectorized<at::native::(anonymous namespace)::"
                "OpaqueType<2u>, unsigned int, 3, 128, 1, 16, 8>(char*, at::native::(anonymous namespace)::"
                "CatArrInputTensorMetadata<T1, T2, T3, T4>, T5, int, unsigned int)")[0] == "memory"
    assert K.canonical("void humming<MmaOpClass, Shape<0u, 2304u>>(Params)") == "humming<MmaOpClass,Shape<0,2304>>"
    # lambdas and parameter lists: kineto spells `{lambda()#2}` and the parameter types, ncu `[lambda() (instance 2)]`, T2
    rec = ("void at::native::vectorized_elementwise_kernel<4, at::native::tanh_kernel_cuda(at::TensorIteratorBase&)::"
           "{lambda()#2}::operator()() const::{lambda(float)#1}, std::array<char*, 2ul>, 0>(int, at::native::"
           "tanh_kernel_cuda(at::TensorIteratorBase&)::{lambda()#2}::operator()() const::{lambda(float)#1}, std::array<char*, 2ul>)")
    ncu_name = ("void at::vectorized_elementwise_kernel<4, at::tanh_kernel_cuda(at::TensorIteratorBase &)::[lambda() (instance 2)]"
                "::operator ()() const::[lambda(float) (instance 1)], std::array<char *, 2>, 0>(int, T2, T3)")
    assert K.canonical(rec) == K.canonical(ncu_name)
    assert K.canonical("Memset (Unknown)") == "Memset" and K.canonical("nvjet_sm90_tst_200x128_TNN") == "nvjet_sm90_tst_200x128_TNN"


def test_an_ncu_job_with_kernels_without_numbers_is_partial_or_failed_never_done(tmp_path):
    o = bare(tmp_path)
    plan = {"context": 1_048_576, "max_batch": 32, "setting": "release", "loads": [16], "job_scenarios": {"D": ["D1"]}}
    o.job = lambda name, params, tag: {"records": ["kernels.json"], "app_id": "ap-1",
                                       "partial": {"missing": ["k_nan"], "measured": 3, "why": "1 kernel(s) without numbers"}}
    row = o._profile_job(plan, {"job": "D", "tag": "D-ncu-tensor", "tool": "ncu-tensor"})
    kinds = [r["kind"] for r in o.read("profile")]
    assert "profile_job_partial" in kinds and "profile_job_done" not in kinds and row["partial"]["missing"] == ["k_nan"]
    o.job = lambda name, params, tag: {"records": ["kernels.json"], "app_id": "ap-2",
                                       "error": "the tool measured nothing: 1 kernel(s) without numbers"}
    row = o._profile_job(plan, {"job": "D", "tag": "D-ncu-tensor-2", "tool": "ncu-tensor"})
    assert row["records"] == [] and "measured nothing" in row["error"]  # the phase counts it as failed
