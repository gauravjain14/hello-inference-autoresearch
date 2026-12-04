"""DeepSeek-V4.1-Flash in the product's engine job: what the real job would start on 4x H200, and what it refuses. The
GPU function is replaced by a recorder, so nothing starts. CPU only.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_deepseek_job.py
"""
from __future__ import annotations

import ast
import contextlib
import copy
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from arc import decide, decider
from arc.planner import api, steps
from arc.spec import RunSpec
from infra.launcher import layout, named_settings, registry

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
REAL = json.loads(named_settings.FILES[0].read_text())  # the file as it is


@pytest.fixture(autouse=True)
def _as_gated(monkeypatch, tmp_path_factory):
    """These tests describe the two settings, not which one is in use today: they run on a copy where `gated` is in use and
    `frozen-1203` waits. So changing the setting in use is an edit of the file and nothing else."""
    d = copy.deepcopy(REAL)
    d["default"] = "gated"
    d["settings"]["frozen-1203"]["gate"] = "waiting"
    f = tmp_path_factory.mktemp("settings") / "deepseek_v41.json"
    f.write_text(json.dumps(d))
    monkeypatch.setattr(named_settings, "FILES", (f,))
    api._plan_cached.cache_clear()
    yield
    api._plan_cached.cache_clear()


SRC = (registry.RESIN.parents[1] / "infra" / "launcher" / "resin_app.py").read_text()
# where the settings sit in the GPU function's argument list, read from the function itself
OVER = [a.arg for n in ast.walk(ast.parse(SRC)) if isinstance(n, ast.FunctionDef) and n.name == "resin"
        for a in n.args.args].index("overrides")
GATED_ENV = {"ARC_HOPPER_MOE": "vllm", "ARC_HOPPER_MOE_DETERMINISTIC": "1", "ARC_HOPPER_INDEXER": "vllm"}


def _deployment(name: str, chunk: int = 2048, **kw) -> dict:
    groups = {"ADP4": (4, 1), "CP4": (1, 4), "DP2CP2": (2, 2)}[name]
    g = steps.Layout(name, 4, *groups, chunk=chunk, **kw)
    return {"chosen": f"decide:{decide.layout_key(g)}", "label": name, "engine": "resin", "gpus": 4,
            "pools": [decide.layout_pools(g)], "chosen_by": "decide", "extrapolated": None}


@pytest.fixture
def job(monkeypatch, tmp_path):
    """The real job_resin with Modal and the GPU function replaced: returns run(params) -> (result, what was started)."""
    from infra.launcher import job as J
    started = []

    from arc.tests.test_detached import Spawned, quiet_apps

    class Fn:
        def remote(self, *a, **kw):
            started.append({"args": a, **kw})
            over = a[OVER]
            topo = kw["topology"]
            return {"points": [], "deployment": {**{k: topo[k] for k in layout.AXES}, "copies": topo["copies"],
                                                 "settings": {"chunk": over.get("chunk")}}}

        def spawn(self, *a, **kw):  # the job spawns its call in a detached app; a test changes `remote` per case
            return Spawned(self.remote(*a, **kw))
    fake = types.ModuleType("infra.launcher.resin_app")
    fake.resin, fake.app = Fn(), None
    import infra.launcher as pkg
    monkeypatch.setitem(sys.modules, "infra.launcher.resin_app", fake)
    monkeypatch.setattr(pkg, "resin_app", fake, raising=False)
    modal = types.ModuleType("modal")
    modal.enable_output = lambda: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setattr(J, "recorded", lambda *a, **k: contextlib.nullcontext(SimpleNamespace(app_id="ap-test")))
    quiet_apps(monkeypatch)
    monkeypatch.setattr(J, "ROOT", tmp_path)
    monkeypatch.setattr(J, "HOME", tmp_path)  # a run's files: never the real ARC_HOME from a test
    for k in ("ARC_JOB_APP", "ARC_JOB_GPU", "ARC_JOB_TIMEOUT", "ARC_RESIN_SRC", "ARC_JOB_FAMILY", "ARC_HF_SECRET"):
        monkeypatch.setenv(k, "x")  # restored after the test, whatever the job sets
    src = registry.RESIN.parents[1]

    def run(model=MODEL, count=4, gpu="H200", **p):
        spec = RunSpec.model_validate({"model": model, "hardware": {"gpu": gpu, "count": count}, "budget_usd": 100, "timeline_h": 24,
                                       "workload": {"kind": "agentx", "mode": "fast", "conc": [16]}})
        started.clear()
        return J.job_resin("t", spec, {"timeout_s": 3600, "conc": [16], "resin_src": str(src), **p}), list(started)
    return run


# ---- what the real job starts -----------------------------------------------------------------------------------------
def test_the_preset_starts_with_the_gated_settings_and_nothing_else(job):
    import os
    res, started = job()
    assert not res.get("error"), res
    (s,) = started
    name, repo, rev, ctx, *_ = s["args"]
    over = s["args"][OVER]
    assert (name, repo, ctx) == ("deepseek-v41-hopper", MODEL, 1_048_576) and len(rev) == 40
    assert over["env"] == GATED_ENV
    assert {k: over[k] for k in ("context", "max_batch", "chunk", "gmu", "draft_tokens")} == {
        "context": 1_048_576, "max_batch": 64, "chunk": 2048, "gmu": 0.85, "draft_tokens": 5}
    assert over["runner_options"] == {"swa_replay_mode": "off", "mixed_steps": False}
    assert not ({"scheduler", "decode_turns", "checkpoint_interval"} & set(over))
    assert {k: s["topology"][k] for k in layout.AXES} == {"world_size": 4, "attn_dp": 4, "attn_tp": 1, "ep": 4, "cp": 1}
    assert os.environ["ARC_JOB_GPU"] == "H200:4" and os.environ["ARC_JOB_FAMILY"] == "deepseek_v41"
    assert res["named_setting"] == {"name": "gated", "gate": "passed"}


@pytest.mark.parametrize("name,dp,cp", [("ADP4", 4, 1), ("CP4", 1, 4), ("DP2CP2", 2, 2)])
@pytest.mark.parametrize("chunk", [2048, 4096, 8192])
def test_each_layout_and_chunk_starts_as_chosen(job, name, dp, cp, chunk):
    res, started = job(layout=_deployment(name, chunk))
    assert not res.get("error"), res
    (s,) = started
    over = s["args"][OVER]
    assert (s["topology"]["attn_dp"], s["topology"]["cp"], s["topology"]["ep"]) == (dp, cp, 4)
    assert over["chunk"] == chunk and over["env"] == GATED_ENV
    rows = {"cp_partition": "rows", "cp_min_rows_per_rank": 128}  # as CP was measured; only where a prompt is split
    assert {k: over["runner_options"].get(k) for k in rows} == (rows if cp > 1 else {k: None for k in rows})


def test_a_lanes_own_settings_win_over_the_preset_and_the_layouts_chunk_wins_over_both(job, tmp_path):
    (tmp_path / "engine").mkdir()
    (tmp_path / "engine" / "resin").symlink_to(registry.RESIN)
    (tmp_path / "arc_engine.json").write_text(json.dumps({"max_batch": 32, "chunk": 1024, "env": {"ARC_HOPPER_TOPK": "x"}}))
    res, (s,) = job(resin_src=str(tmp_path), layout=_deployment("CP4", 8192))
    over = s["args"][OVER]
    assert over["max_batch"] == 32 and over["chunk"] == 8192 and over["env"] == {**GATED_ENV, "ARC_HOPPER_TOPK": "x"}


def test_an_engine_that_ran_another_chunk_is_an_error(job, monkeypatch):
    from infra.launcher import job as J
    app = sys.modules["infra.launcher.resin_app"]
    real = app.resin.remote

    def other(*a, **kw):
        r = real(*a, **kw)
        r["deployment"]["settings"]["chunk"] = 2048
        return r
    app.resin.remote = other
    res, _ = job(layout=_deployment("CP4", 8192))
    assert "chunks of 2048" in res["error"] and J


# ---- what it refuses, before any GPU work -------------------------------------------------------------------------------
def _pool(**kw):
    d = _deployment("ADP4")
    d["pools"][0].update(kw)
    return d


@pytest.mark.parametrize("lay,why", [
    (_pool(tp=4, dp_attention=1, cp=1), "does not support attn_tp 4"),
    (_deployment("CP4", 8192, checkpoint=131072), "no setting for it"),
    (_pool(chunk=100), "in steps of 128"),
    (_pool(chunk=131072), "in steps of 128"),
    (_pool(dp_attention=3), "do not divide 4 GPUs"),
    (_pool(host_kv=True), "host KV tier"),
    (_pool(ep=1), "is not one of this model's"),  # every expert split over the GPUs: never run
    (_pool(ep=2), "is not one of this model's"),
    (_pool(gpus=4, engines=4, gpus_per_engine=1, dp_attention=1, ep=1), "preset runs on 4 GPU(s), not 1"),
])
def test_a_layout_it_cannot_run_is_refused_with_the_reason(job, lay, why):
    res, started = job(layout=lay)
    assert why in res["error"] and started == []


@pytest.mark.parametrize("gpu,count", [("H100", 4), ("H200", 8), ("H200", 2), ("B300", 4)])
def test_other_hardware_is_refused_with_the_reason(job, gpu, count):
    res, started = job(gpu=gpu, count=count)
    assert "no Resin registry runner" in res["error"] and started == []


def test_two_copies_on_eight_gpus_are_refused_because_nobody_ran_them(job):
    d = _deployment("ADP4")
    d["pools"][0].update(gpus=8, engines=2)
    d["gpus"] = 8
    res, started = job(count=8, layout=d)
    assert "2 engine copies" in res["error"] and started == []


def test_other_models_start_exactly_as_before(job):
    res, (s,) = job(model="openai/gpt-oss-20b", count=1)
    assert not res.get("error") and s["args"][OVER] == {} and "named_setting" not in res


# ---- the settings file ----------------------------------------------------------------------------------------------
DATA = {**copy.deepcopy(REAL), "default": "gated"}
DATA["settings"]["frozen-1203"]["gate"] = "waiting"


def test_the_file_is_one_setting_per_line_and_its_default_has_passed_the_gate():
    real = Path(named_settings.__file__).with_name("deepseek_v41.json")
    lines = [ln for ln in real.read_text().splitlines() if '"gate":' in ln and '"from":' in ln]
    assert len(lines) == len(REAL["settings"])
    named_settings.check(json.loads(real.read_text()))
    assert REAL["settings"][REAL["default"]]["gate"] == "passed"  # whichever is in use
    if REAL["settings"]["frozen-1203"]["gate"] == "passed":  # it may only pass with its facts on record
        assert REAL["settings"]["frozen-1203"]["gate_facts"]["files"]


def _with(monkeypatch, tmp_path, change):
    d = copy.deepcopy(DATA)
    change(d)
    f = tmp_path / "s.json"
    f.write_text(json.dumps(d))
    monkeypatch.setattr(named_settings, "FILES", (f,))


def test_a_new_setting_is_an_edit_of_the_file_only(job, monkeypatch, tmp_path):
    def add(d):
        d["settings"]["frozen"] = {**copy.deepcopy(d["settings"]["gated"]), "from": "test", "decode_turns": [4, True],
                                   "scheduler": {"prefill_budget_while_decoding": 4096},
                                   "engine": {**d["settings"]["gated"]["engine"], "chunk": 4096, "checkpoint_interval": 131072}}
        d["default"] = "frozen"
    _with(monkeypatch, tmp_path, add)
    res, (s,) = job()
    over = s["args"][OVER]
    assert over["chunk"] == 4096 and over["decode_turns"] == [4, True] and over["checkpoint_interval"] == 131072
    assert over["scheduler"] == {"prefill_budget_while_decoding": 4096} and res["named_setting"]["name"] == "frozen"


@pytest.mark.parametrize("change,why", [
    (lambda d: d["settings"]["gated"].update(gate="waiting"), "has not passed its gate"),
    (lambda d: d["settings"]["gated"]["engine"].update(chunck=1), "unknown chunck"),
    (lambda d: d["settings"]["gated"]["runner"].update(swa="x"), "unknown swa"),
    (lambda d: d["settings"]["gated"]["env"].update(PATH="/x"), "is not an ARC_ or RESIN_ name"),
    (lambda d: d["settings"]["gated"].update(decode_turns=[0, True]), "is not [steps"),
    (lambda d: d.update(default="nope"), "is not in the file"),
])
def test_a_wrong_or_ungated_setting_stops_the_job_before_any_gpu(job, monkeypatch, tmp_path, change, why):
    _with(monkeypatch, tmp_path, change)
    res, started = job()
    assert why in res["error"] and started == []


def test_an_ungated_or_broken_settings_file_refuses_its_model_in_the_plan_too(monkeypatch, tmp_path):
    topo = {"attn_dp": 4, "cp": 1, "ep": 4}
    assert named_settings.refusal(MODEL, "H200", 4, 4, topo) is None
    _with(monkeypatch, tmp_path, lambda d: d["settings"]["gated"].update(gate="waiting"))
    assert "has not passed its gate" in named_settings.refusal(MODEL, "H200", 4, 4, topo)
    _with(monkeypatch, tmp_path, lambda d: d.update(default="nope"))
    assert "can't be used" in named_settings.refusal(MODEL, "H200", 4, 4, topo)
    assert named_settings.refusal("openai/gpt-oss-20b", "H200", 1, 1, {}) is None  # a mistake here never stops another model


def test_every_runner_option_in_the_file_is_one_the_engine_takes():
    src = (registry.RESIN / "models/cuda/resin_models_cuda/deepseek_v41/cuda.py").read_text()
    cls = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ClassDef) and n.name == "DeepSeekV41CudaRunner")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    takes = {a.arg for a in init.args.kwonlyargs}
    assert named_settings.RUNNER <= takes, named_settings.RUNNER - takes


# ---- the plan and the decision step see the same thing ----------------------------------------------------------------
def test_the_plan_marks_tp_as_not_deployable_and_picks_one_the_engine_can_run():
    j = api.plan(api.PlanRequest(model=MODEL, hardware={"gpu": "H200", "count": 4}))
    cands = {c["id"]: c for c in j["candidates"]}
    for c in cands.values():
        tp = c["pools"][0]["tp"] > 1 and c["pools"][0]["dp_attention"] == 1
        assert not (tp and c["deployable"]), c["label"]
    picked = [cands[v] for v in j["picks"].values() if v]
    assert picked and all(c["deployable"] for c in picked)
    for c in picked:  # the gated split, never another one the model merely could run
        assert (c["pools"][0]["dp_attention"], c["pools"][0]["ep"]) == (4, 4), c["label"]


def test_the_decision_step_may_try_these_layouts_on_a_real_run_now():
    o = SimpleNamespace(dry=False, spec=SimpleNamespace(model=MODEL, hardware=SimpleNamespace(gpu="H200", count=4)))
    d = decider.Decider(o)
    for name, dp, cp in (("ADP4", 4, 1), ("CP4", 1, 4), ("DP2CP2", 2, 2)):
        assert d.refusal(steps.Layout(name, 4, dp, cp, 8192)) is None
    assert "no setting for it" in d.refusal(steps.Layout("CP4", 4, 1, 4, 8192, "lc", 8192))


def test_a_release_after_a_layout_switch_serves_the_switched_layout():
    from arc import release
    recs = {"loop": [{"kind": "integration", "commit": "c1", "result": {"engine_config": {"topology": {"cp": 1}}}},
                     {"kind": "layout_baseline", "commit": "c1", "result": {"engine_config": {"topology": {"cp": 4}, "chunk": 8192}}}],
            "phases": []}
    assert release.measured_config(lambda s: recs.get(s, []), "c1")["topology"] == {"cp": 4}


# ---- the start test (infra/launcher/deepseek_smoke.py) -------------------------------------------------------------------
def test_the_start_test_asks_for_the_preset_and_fails_on_anything_else_that_ran(capsys):
    from infra.launcher import deepseek_smoke as S
    want = S.plan("CP4", 4096)
    assert want["topology"]["cp"] == 4 and want["setting"]["env"] == GATED_ENV
    good = {"deployment": {**want["topology"], "settings": {"chunk": 4096, "runner_options": want["setting"]["engine"]["runner_options"]}},
            "engine_config": {"env": GATED_ENV}, "step": {"regimes": [{"wall_ms": 22.0}]}, "points": [{"conc": 1, "requests": 9, "errors": 0}]}
    assert all(c["ok"] for c in S.verdict(good, want))
    for change in ({"error": "x"}, {"engine_config": {"env": {}}}, {"step": {}}, {"points": []}, {"points": [{"requests": 9, "errors": 1}]},
                   {"deployment": {**good["deployment"], "cp": 1}}, {"deployment": {**good["deployment"], "settings": {"chunk": 2048}}}):
        assert not all(c["ok"] for c in S.verdict({**good, **change}, want)), change
    assert S.main(["--label", "t", "--chunk", "100", "--dry"]) == 1 and "steps of 128" in capsys.readouterr().out


def test_the_start_test_takes_the_guarded_four_gpu_lease(job, monkeypatch, tmp_path):
    from arc import gpu_lease, remote_end
    from infra.launcher import deepseek_smoke as S, job as J
    seen = []

    @contextlib.contextmanager
    def lease(gpus, label, wait_s=0):
        seen.append(("lease", gpus, label))
        yield "L1"

    @contextlib.contextmanager
    def guarded(lease_, app, *, label, run, gpus, record):
        with lease_:
            seen.append(("guarded", gpus, label))
            yield SimpleNamespace(app_id="ap-test")
    monkeypatch.setattr(gpu_lease, "gpu_lease", lease)
    monkeypatch.setattr(remote_end, "guarded", guarded)
    monkeypatch.setattr(S.ledger, "ROOT", tmp_path)
    # S.main sets the job module's RECORD for its process (a path under tmp_path here): restored after the test, or the
    # next test that starts a job writes its record into this test's folder, removed once it passes
    monkeypatch.setattr(J, "RECORD", J.RECORD)
    before = J.recorded
    assert S.main(["--label", "ds", "--layout", "ADP4"]) == 1  # the recorder returns no points, so the verdict is FAIL
    assert seen == [("lease", 4, "ds"), ("guarded", 4, "ds")] and J.recorded is before
    (f,) = (tmp_path / "state" / "gpu_smoke").glob("ds-*.json")
    assert json.loads(f.read_text())["pass"] is False


# ---- forced acceptance: the proof's AgentX point only ---------------------------------------------------------------------
def test_forced_acceptance_reaches_the_engine_only_without_the_gates_checks(job):
    app = sys.modules["infra.launcher.resin_app"]
    real = app.resin.remote
    app.resin.remote = lambda *a, **kw: {**real(*a, **kw), "synthetic_al": a[OVER].get("synthetic_al"), "points": [{"conc": 16}]}
    res, (s,) = job(synthetic_al=3.51, skip_accuracy=True)
    assert s["args"][OVER]["synthetic_al"] == 3.51 and "forced acceptance 3.51" in res["points"][0]["spec"] and not res.get("error")
    for p in ({"synthetic_al": 3.51}, {"synthetic_al": 3.51, "skip_accuracy": True, "oracle_file": "x"}):
        res, started = job(**p)
        assert "can't run with the gate's checks" in res["error"] and started == []
    res, (s,) = job(skip_accuracy=True)
    assert "synthetic_al" not in s["args"][OVER]


def test_a_point_is_an_error_when_the_engine_did_not_force_what_was_asked(job):
    res, _ = job(synthetic_al=3.51, skip_accuracy=True)  # the recorder reports no forced acceptance
    assert "forced None tokens per step" in res["error"]


def test_the_worker_forces_it_just_before_a_load_and_never_in_a_release():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rw", registry.RESIN.parents[1] / "infra" / "launcher" / "resin_worker.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    calls, out = [], {}
    r = SimpleNamespace(set_synthetic_acceptance=calls.append)
    W.force_acceptance(r, {}, out)
    assert calls == [] and out == {}
    W.force_acceptance(r, {"synthetic_al": 3.51}, out)
    assert calls == [3.51] and out == {"synthetic_al": 3.51}
    with pytest.raises(ValueError, match="benchmarks only"):
        W.force_acceptance(r, {"synthetic_al": 3.51}, {}, release=True)
    with pytest.raises(ValueError, match="can't force"):
        W.force_acceptance(SimpleNamespace(), {"synthetic_al": 3.51}, {})
    src = (registry.RESIN.parents[1] / "infra" / "launcher" / "resin_worker.py").read_text()
    assert src.index("# 1. fidelity on identical ids") < src.rindex("force_acceptance(runner, e, result)") < src.index("# 4. serve")
    # the orchestrator asks for it only as the fixed benchmark's, from the file's per-model row (lead, 2026-12-03); the
    # worker forces it after the fidelity, accuracy and timing passes (above), so a gate's checks still verify for real
    orch = (registry.RESIN.parents[1] / "arc" / "orchestrator.py").read_text()
    assert orch.count("synthetic_al") == orch.count('"synthetic_al": fixed_benchmark.forced_al(') == 1


def test_the_start_test_says_what_load_it_will_run(capsys):
    from infra.launcher import deepseek_smoke as S
    assert S.main(["--label", "t", "--agentx", "16", "--al", "3.51", "--dry"]) == 0
    assert json.loads(capsys.readouterr().out)["load"] == {"agentx_users": 16, "seconds": 1200, "forced_tokens_per_step": 3.51}
    assert S.main(["--label", "t", "--al", "3.51", "--dry"]) == 1
    assert S.spec(16, 1200).workload.kind == "agentx"


# ---- the speed lane's frozen setting: in the file, waiting for its gate ---------------------------------------------------
FROZEN = "frozen-1203"
FLAGS = {"ARC_HOPPER_MOE": "vllm", "ARC_HOPPER_MOE_DETERMINISTIC": "1", "ARC_HOPPER_INDEXER": "vllm", "ARC_HOPPER_FP8_GEMM": "native",
         **{k: "1" for k in ("RESIN_KF_MOE_EPILOGUE", "RESIN_KF_HC_QUANT", "RESIN_STACK_PREFILL_HC", "RESIN_STACK_PREFILL_ROUTER_GEMM",
                             "RESIN_STACK_SKIP_PLACEHOLDER", "RESIN_STACK_CP_MOE_REDUCE", "RESIN_STACK_TURN_EVICTION", "RESIN_STACK_SHORT_FIRST",
                             "RESIN_STACK_NO_TAIL_SPLIT", "RESIN_STACK_TOKEN_MEMO")}}


def _use_frozen(monkeypatch, tmp_path, gate="passed"):
    def change(d):
        d["default"] = FROZEN
        d["settings"][FROZEN]["gate"] = gate
    _with(monkeypatch, tmp_path, change)


def test_the_frozen_setting_has_passed_its_gate_on_its_facts_and_is_not_the_default():
    """The real file (lead's decision, 2026-12-03): frozen-1203 passed on GSM8K against vLLM by the owner's rule and on its start
    proof in the product's own job; the default stays `gated` until the fixed benchmark; frozen-1203-a waits for its own proof."""
    f = REAL["settings"][FROZEN]
    assert f["gate"] == "passed" and REAL["default"] == "gated" and REAL["settings"]["frozen-1203-a"]["gate"] == "waiting"
    g = f["gate_facts"]
    assert g["gsm8k"]["ours"].startswith("1274 of 1319") and g["gsm8k"]["vllm"].startswith("1275 of 1319")
    assert 1274 >= 1275 - 0.005 * 1319  # at most 0.5 points below vLLM: the owner's rule
    assert "passed" in g["proof_b"]["result"] and len(g["proof_b"]["files"]) == 2 and "FAIL" in g["proof_b"]["files"][0]


def test_a_setting_whose_gate_waits_is_refused_even_as_the_default(job, monkeypatch, tmp_path):
    """On a copy of the file where frozen-1203 waits (the fixture): a waiting setting never starts."""
    assert DATA["settings"][FROZEN]["gate"] == "waiting"  # the copy, not the real file
    _use_frozen(monkeypatch, tmp_path, gate="waiting")
    res, started = job()
    assert "has not passed its gate" in res["error"] and started == []


def test_once_gated_the_frozen_setting_starts_exactly_as_the_freeze_line_says(job, monkeypatch, tmp_path):
    _use_frozen(monkeypatch, tmp_path)
    res, (s,) = job()
    over = s["args"][OVER]
    assert {k: s["topology"][k] for k in layout.AXES} == {"world_size": 4, "attn_dp": 1, "attn_tp": 1, "ep": 4, "cp": 4}
    assert over["env"] == FLAGS
    assert {k: over[k] for k in ("context", "max_batch", "chunk", "gmu", "draft_tokens", "checkpoint_interval")} == {
        "context": 1_048_576, "max_batch": 32, "chunk": 4096, "gmu": 0.85, "draft_tokens": 5, "checkpoint_interval": 131_072}
    assert over["runner_options"] == {"swa_replay_mode": "compact", "swa_replay_tokens": 140, "mixed_steps": False,
                                      "cp_partition": "rows", "cp_min_rows_per_rank": 128}
    assert over["scheduler"] == {"max_batch_tokens": 131_072, "prefill_budget_while_decoding": 4096} and over["decode_turns"] == [4, True]
    assert res["named_setting"] == {"name": FROZEN, "gate": "passed"}


def test_the_frozen_setting_runs_on_its_own_split_only_and_the_plan_offers_it(job, monkeypatch, tmp_path):
    _use_frozen(monkeypatch, tmp_path)
    for name in ("ADP4", "DP2CP2"):
        res, started = job(layout=_deployment(name))
        assert "is not one of this model's (attn_dp 1, cp 4, ep 4)" in res["error"] and started == []
    api._plan_cached.cache_clear()
    try:
        j = api.plan(api.PlanRequest(model=MODEL, hardware={"gpu": "H200", "count": 4}))
    finally:
        api._plan_cached.cache_clear()
    cands = {c["id"]: c for c in j["candidates"]}
    picked = [cands[v] for v in j["picks"].values() if v]
    assert picked and all(c["deployable"] and (c["pools"][0]["cp"], c["pools"][0]["ep"]) == (4, 4) for c in picked)


def test_the_gated_default_plans_exactly_as_before_the_frozen_setting_existed():
    api._plan_cached.cache_clear()
    j = api.plan(api.PlanRequest(model=MODEL, hardware={"gpu": "H200", "count": 4}))
    assert all(c["pools"][0]["cp"] == 1 for c in j["candidates"])


def test_no_setting_copies_the_benchmarks_tricks():
    text = json.dumps(DATA["settings"]).lower()
    assert "3.51" not in text and "synthetic" not in text and "ignore_eos" not in text and "stop" not in text
    assert not {"synthetic_al", "ignore_eos"} & (named_settings.ENGINE | named_settings.RUNNER | named_settings.SCHEDULER)


@pytest.mark.parametrize("env", [{"ARC_INDEXER_CANDIDATE_SCORING": "1"}, {"ARC_HOPPER_MOE_DETERMINISTIC": "0"}, {"ARC_MOE_TILE_ROWS": "routed"}])
def test_the_switches_that_must_stay_off_are_refused_wherever_they_come_from(job, monkeypatch, tmp_path, env):
    k = next(iter(env))
    res, started = job(engine_env=env)  # a config search or a probe
    assert f"{k}={env[k]} must stay off" in res["error"] and started == []
    (tmp_path / "engine").mkdir()
    (tmp_path / "engine" / "resin").symlink_to(registry.RESIN)
    (tmp_path / "arc_engine.json").write_text(json.dumps({"env": env}))  # a lane's own settings
    res, started = job(resin_src=str(tmp_path))
    assert "must stay off" in res["error"] and started == []
    _with(monkeypatch, tmp_path, lambda d: d["settings"]["gated"]["env"].update(env))  # the file itself
    res, started = job()
    assert "must stay off" in res["error"] and started == []


def test_every_flag_set_is_read_by_the_engine_and_one_that_is_not_is_named_as_such():
    code = "".join(f.read_text(errors="replace") for d in ("models", "crates", "resin") for f in (registry.RESIN / d).rglob("*")
                   if f.suffix in (".py", ".rs") and "tests" not in f.parts)
    for name, s in DATA["settings"].items():
        unread = [k for k in s["env"] if k not in code]
        assert not unread, (name, unread)
        assert all(k not in code for k in s.get("not_used") or {}), name


def test_a_start_never_takes_another_setting_than_the_one_in_use(capsys):
    from infra.launcher import deepseek_smoke as S
    assert S.main(["--label", "t", "--layout", "CP4", "--chunk", "4096", "--setting", FROZEN, "--dry"]) == 0
    assert json.loads(capsys.readouterr().out)["setting"]["name"] == FROZEN
    with pytest.raises(SystemExit):
        S.main(["--label", "t", "--setting", FROZEN])


def test_the_frozen_settings_gate_facts_name_their_files_and_what_was_not_tested():
    g = DATA["settings"][FROZEN]["gate_facts"]
    assert any("dsv41-ours-1203-045651" in f for f in g["files"]) and any("dsv41-vllm-1203-042004" in f for f in g["files"])
    assert any("1,048,576" in x for x in g["not_tested"]) and "a soak" in g["not_tested"] and "HumanEval in full" in g["not_tested"]
    assert any("accuracy" in x for x in g["not_tested"]) and any("not read back" in x for x in g["not_tested"])
    assert not any("product's own engine job" == x[-len("product's own engine job"):] and x.startswith("this setting") for x in g["not_tested"])  # proof B ran it
    b = g["proof_b"]
    assert b["decode_step_ms_1_user"] == 13.5 and "130,055" in b["long_prompt"] and "16 of 16" in b["result"]
    assert "FAIL" in b["files"][0] and "regraded" in b["files"][1] and "never finished loading" in b["first_try"]  # the misses stay on record
    assert g["gsm8k"]["ours"].startswith("1274 of 1319") and g["gsm8k"]["vllm"].startswith("1275 of 1319")


def test_the_container_reads_the_gpu_count_the_job_was_started_with():
    """The module is imported again inside the container, which has none of this machine's settings. A real start on 4 GPUs
    counted 1 (2026-12-03 05:20), so what the function is given must be enough to count them."""
    import os
    import subprocess
    root = str(registry.RESIN.parents[1])
    code = "import sys, json; sys.path.insert(0, %r); from infra.launcher import resin_app as R; print(json.dumps([R.NGPU, R.TIMEOUT, R.FAMILY, R.CONTAINER_ENV]))" % root
    base = {k: v for k, v in os.environ.items() if not k.startswith("ARC_JOB_")}

    def read(env):
        out = subprocess.run([sys.executable, "-c", code], env={**base, **env}, capture_output=True, text=True, check=True, cwd=root)
        return json.loads(out.stdout.splitlines()[-1])
    here = read({"ARC_JOB_GPU": "H200:4", "ARC_JOB_TIMEOUT": "2872", "ARC_JOB_FAMILY": "deepseek_v41"})
    inside = read(here[3])  # only what the function is given
    assert here[:3] == inside[:3] == [4, 2872, "deepseek_v41"]
    for fn in ("def resin(", "def check("):  # both functions get it
        head = SRC[:SRC.index(fn)].rsplit("@app.function", 1)[1]
        assert "env=CONTAINER_ENV" in head, fn


# ---- proof B: settings read from the engine, saved answers, the 100k-token prompt, free memory --------------------------------
def _full(monkeypatch, tmp_path):
    """A result where everything is right, for the frozen setting on CP4."""
    _use_frozen(monkeypatch, tmp_path)
    from infra.launcher import deepseek_smoke as S
    want = S.plan("CP4", 4096)
    e = want["setting"]["engine"]
    res = {"deployment": {**want["topology"], "settings": {"chunk": 4096, "runner_options": e["runner_options"]}},
           "engine_config": {"env": want["setting"]["env"]}, "step": {"regimes": [{"batch": 1, "wall_ms": 14.2}, {"batch": 16, "wall_ms": 24.0}]},
           "points": [{"conc": 16, "requests": 90, "errors": 0}],
           "read_back": {"scheduler": {**e["scheduler"], "prefill_chunk_size": 4096}, "context_length": 1_048_576, "max_running_requests": 32,
                         "runner": {k: v for k, v in e["runner_options"].items() if k != "mixed_steps"},  # where the worker puts each one
                         "runner_config": {"mixed_steps": False, "max_batch_tokens": 131072, "prefill_chunk_size": 4096}, "decode_turns": [4, True], "overlap_while_prefilling": want["setting"]["env"].get("RESIN_STACK_TURN_OVERLAP") == "1",
                         "flags_as_asked": {k: True for k in want["setting"]["env"]}},
           "probe": [{"name": "q0", "text": "The sky is blue because air scatters blue light most."},
                     {"name": "long_100k", "text": "48213", "usage": {"prompt_tokens": 101_000}, "first_token_s": 2.9}],
           "gpu_memory_left": [{"free_mib": 9000, "total_mib": 143771}] * 4}
    return S, want, res


def test_proof_b_passes_only_when_every_part_is_right(monkeypatch, tmp_path):
    S, want, res = _full(monkeypatch, tmp_path)
    assert all(c["ok"] for c in S.verdict(res, want, full=True)), [c for c in S.verdict(res, want, full=True) if not c["ok"]]
    rb = res["read_back"]
    wrong = [{"read_back": {**rb, "scheduler": {**rb["scheduler"], "prefill_budget_while_decoding": None}}},
             {"read_back": {**rb, "context_length": 163_840}}, {"read_back": {**rb, "runner": {**rb["runner"], "cp_partition": "attention"}}},
             {"read_back": {**rb, "runner_config": {**rb["runner_config"], "mixed_steps": True}}}, {"read_back": {**rb, "runner_config": {}}},
             {"read_back": {**rb, "overlap_while_prefilling": True}}, {"read_back": {**rb, "overlap_while_prefilling": None}},
             {"read_back": {**rb, "decode_turns": [1, False]}}, {"read_back": {**rb, "flags_as_asked": {**rb["flags_as_asked"], "RESIN_STACK_PREFILL_HC": False}}},
             {"read_back": {"error": "x"}}, {"read_back": {**rb, "flags_as_asked": {}}},
             {"step": {"regimes": [{"batch": 1, "wall_ms": 25.0}]}}, {"step": {"regimes": [{"batch": 16, "wall_ms": 14.0}]}},
             {"probe": [{"name": "q0", "text": ""}]}, {"probe": [{"name": "long_100k", "text": "I could not find it"}]},
             {"probe": [{"name": "q0", "text": "ok", "error": "HTTP 500"}]}, {"probe": []}, {"gpu_memory_left": [{"free_mib": 1}] * 3}]
    for change in wrong:
        assert not all(c["ok"] for c in S.verdict({**res, **change}, want, full=True)), change


def test_proof_b_asks_short_questions_and_one_long_one_with_a_hidden_fact():
    from infra.launcher import deepseek_smoke as S
    q = S.questions()
    assert [x["name"] for x in q][-1] == "long_100k" and len(q) == 7 and q[-1]["text"].count(S.NEEDLE) == 1
    assert len(q[-1]["text"]) > 400_000 and all(x["max_tokens"] <= 200 for x in q)
    mid = q[-1]["text"].index(S.NEEDLE) / len(q[-1]["text"])
    assert 0.3 < mid < 0.7  # in the middle: a model that only sees the ends misses it


def test_the_probe_saves_the_text_the_first_token_time_and_the_usage(monkeypatch):
    """Against a small server that streams three pieces, like the engine's."""
    import http.server
    import threading

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            self.send_response(200 if "fail" not in body["messages"][0]["content"] else 500)
            self.end_headers()
            if "fail" in body["messages"][0]["content"]:
                return
            for piece in ("The sky ", "is blue."):
                self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n".encode())
            self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 12, 'completion_tokens': 4}})}\n\ndata: [DONE]\n\n".encode())

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    from infra.launcher import resin_app as R
    out = R._probe(f"http://127.0.0.1:{srv.server_address[1]}", MODEL, [{"name": "a", "text": "hi"}, {"name": "b", "text": "please fail"}])
    srv.shutdown()
    by = {o["name"]: o for o in out}
    assert by["a"]["text"] == "The sky is blue." and by["a"]["usage"]["prompt_tokens"] == 12 and by["a"]["first_token_s"] is not None
    assert "error" in by["b"] and by["b"]["text"] == ""  # one failed question does not lose the others


def test_the_settings_are_read_from_the_engine_and_a_flag_is_only_ever_yes_or_no(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("rw2", registry.RESIN.parents[1] / "infra" / "launcher" / "resin_worker.py")
    W = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(W)
    sc = SimpleNamespace(max_batch_tokens=131072, prefill_chunk_size=4096, mixed_steps=False, prefill_budget_while_decoding=4096)
    eng = SimpleNamespace(scheduler_config=sc, max_running_requests=32, context_length=1_048_576, prefix_cache_stats=object(),
                          decode_turns=SimpleNamespace(decode_steps_per_prefill=4, decode_on_prefilling_ranks=True))
    run = SimpleNamespace(runner_config=sc, _swa_replay_mode="compact", _swa_replay_tokens=140, cp_partition="rows", cp_min_rows_per_rank=128,
                          speculative_draft_tokens=5)
    monkeypatch.setenv("ARC_TEST_FLAG_A", "1")
    out = W.read_back(eng, run, {"ARC_TEST_FLAG_A": "1", "ARC_TEST_FLAG_B": "1"})
    assert out["runner"]["cp_partition"] == "rows" and out["decode_turns"] == [4, True] and out["scheduler"]["prefill_budget_while_decoding"] == 4096
    assert out["flags_as_asked"] == {"ARC_TEST_FLAG_A": True, "ARC_TEST_FLAG_B": False}
    assert "values" not in out and all(isinstance(v, bool) for v in out["flags_as_asked"].values())
    assert isinstance(W.read_back(eng, SimpleNamespace(runner_config=sc), {})["runner"]["cp_partition"], type(None))


def test_the_gated_setting_in_use_would_still_start_from_the_proof_command(capsys):
    from infra.launcher import deepseek_smoke as S
    assert S.main(["--label", "t", "--layout", "CP4", "--chunk", "4096", "--full", "--users", "16", "--setting", FROZEN, "--dry"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["setting"]["name"] == FROZEN and out["load"] == "fixed, 16 users, 30 s"


# ---- frozen-1203-a: frozen-1203 plus Fix A (decode steps prepared ahead while prompts wait) ------------------------------------
FIX_A = "frozen-1203-a"


def test_fix_a_is_the_frozen_line_plus_one_flag_and_waits():
    a, f = DATA["settings"][FIX_A], DATA["settings"][FROZEN]
    assert a["gate"] == "waiting" and DATA["default"] == "gated"
    assert {k: v for k, v in a["env"].items() if k != "RESIN_STACK_TURN_OVERLAP"} == f["env"] and a["env"]["RESIN_STACK_TURN_OVERLAP"] == "1"
    assert {k: v for k, v in a.items() if k not in ("env", "gate_facts", "from", "label")} == {k: v for k, v in f.items() if k not in ("env", "gate_facts", "from", "label")}
    assert a["decode_turns"] == [4, True]  # the switch needs the second part: without it the engine refuses it


def test_fix_as_record_holds_its_numbers_and_what_was_not_tested():
    g = DATA["settings"][FIX_A]["gate_facts"]
    assert g["gsm8k"]["ours"].startswith("1271 of 1319") and g["gsm8k"]["vllm"].startswith("1275 of 1319")
    assert 1271 >= 1275 - 6 and g["agentx_16_users_1200_s"]["p90_tokens_per_s_per_user"] == 56.7 and g["agentx_16_users_1200_s"]["errors"] == 0
    assert "proof_b" not in g  # proof B ran without the switch: its result is not this setting's
    assert any("without the switch" in x for x in g["not_tested"]) and all(any(w in x for x in g["not_tested"]) for w in ("HumanEval", "long prompts", "soak", "1,048,576"))


def test_fix_a_is_not_used_by_any_start_until_it_is_the_setting_in_use(capsys):
    from infra.launcher import deepseek_smoke as S
    assert S.main(["--label", "t", "--layout", "CP4", "--chunk", "4096", "--full", "--setting", FIX_A, "--dry"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["setting"]["env"]["RESIN_STACK_TURN_OVERLAP"] == "1" and len(out["setting"]["env"]) == 15


def test_the_engines_own_switch_is_read_back(monkeypatch):
    """Through the engine's real class and its own rule for the flag, so a renamed field or a moved rule fails here."""
    import importlib.util
    import sys
    from dataclasses import replace
    root = registry.RESIN.parents[1]
    spec = importlib.util.spec_from_file_location("dt", root / "engine" / "resin" / "resin" / "backend" / "decode_turns.py")
    dt = importlib.util.module_from_spec(spec)
    sys.modules["dt"] = dt  # a dataclass looks its module up
    spec.loader.exec_module(dt)
    sw = importlib.util.spec_from_file_location("rw3", root / "infra" / "launcher" / "resin_worker.py")
    W = importlib.util.module_from_spec(sw)
    sw.loader.exec_module(W)
    sc = SimpleNamespace(max_batch_tokens=131072, prefill_chunk_size=4096, mixed_steps=False, prefill_budget_while_decoding=4096)
    base = dt.DecodeTurns(4, True)
    for turns, want in ((base, False), (replace(base, overlap_while_prefilling=True), True)):
        eng = SimpleNamespace(scheduler_config=sc, max_running_requests=32, context_length=1, prefix_cache_stats=None, decode_turns=turns)
        out = W.read_back(eng, SimpleNamespace(runner_config=sc), {})
        assert out["overlap_while_prefilling"] is want and out["decode_turns"] == [4, True]
    old = SimpleNamespace(decode_steps_per_prefill=4, decode_on_prefilling_ranks=True)  # an engine without the switch
    eng = SimpleNamespace(scheduler_config=sc, max_running_requests=32, context_length=1, prefix_cache_stats=None, decode_turns=old)
    assert W.read_back(eng, SimpleNamespace(runner_config=sc), {})["overlap_while_prefilling"] is None


def test_the_start_proof_fails_when_the_switch_did_not_take(monkeypatch, tmp_path):
    S, want, res = _full(monkeypatch, tmp_path)
    want["setting"]["env"]["RESIN_STACK_TURN_OVERLAP"] = "1"  # as frozen-1203-a asks
    res["engine_config"]["env"] = want["setting"]["env"]
    res["read_back"]["flags_as_asked"] = {k: True for k in want["setting"]["env"]}  # the flag is set, but the engine ignored it
    res["read_back"]["overlap_while_prefilling"] = False
    bad = [c["check"] for c in S.verdict(res, want, full=True) if not c["ok"]]
    assert bad == ["the engine prepares decode steps ahead while prompts wait, as the setting says"]
    res["read_back"]["overlap_while_prefilling"] = True
    assert all(c["ok"] for c in S.verdict(res, want, full=True))
