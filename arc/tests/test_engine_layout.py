"""The engine job runs the layout the run saved: Resin's topology from the plan's pools, engine settings from the
model's Resin preset, and a record of what actually ran. CPU only: no GPU, Modal or model API."""
from __future__ import annotations

from infra.launcher import registry


def test_the_registry_gives_each_presets_topology_and_engine_settings():
    rr = registry.resin_runner("openai/gpt-oss-120b", "H200", 2)
    assert rr["supported"]
    assert rr["topology"] == {"world_size": 2, "attn_dp": 1, "attn_tp": 2, "ep": 1, "cp": 1}
    assert rr["engine"] == {"max_batch": 128, "chunk": 8192, "gmu": 0.95}
    one = registry.resin_runner("openai/gpt-oss-20b", "H200", 1)
    assert one["topology"] == {"world_size": 1, "attn_dp": 1, "attn_tp": 1, "ep": 1, "cp": 1}


# ---- the plan's layout as Resin's topology (infra/launcher/layout.py) -------------------------------------------------
import pytest  # noqa: E402

from infra.launcher import layout  # noqa: E402

PRESET_120B = {"world_size": 2, "attn_dp": 1, "attn_tp": 2, "ep": 1, "cp": 1}


def _pool(**kw) -> dict:
    p = {"role": "serve", "gpus": 2, "engines": 1, "gpus_per_engine": 2, "tp": 2, "pp": 1, "ep": 1,
         "dp_attention": 1, "cp": 1}
    return {**p, **kw}


def _layout(*pools, chosen="x", label="TP2") -> dict:
    return {"chosen": chosen, "label": label, "engine": "vllm", "gpus": sum(p["gpus"] for p in pools),
            "pools": list(pools), "chosen_by": "planner", "extrapolated": None}


def test_each_single_engine_layout_maps_to_resins_topology():
    # tensor parallel: the 120b preset's own layout
    assert {k: v for k, v in layout.topology(_layout(_pool()), PRESET_120B, 2).items() if k in layout.AXES} == \
        PRESET_120B
    # TP with expert parallelism
    t = layout.topology(_layout(_pool(ep=2), label="TP2+EP2"), PRESET_120B, 2)
    assert (t["attn_tp"], t["attn_dp"], t["ep"]) == (2, 1, 2)
    # DP attention with EP: the planner's pool says tp 1 (experts by EP); infra/h200's DeepSeek ADP4 x EP4
    t = layout.topology(_layout(_pool(gpus=4, gpus_per_engine=4, tp=1, ep=4, dp_attention=4)), PRESET_120B, 4)
    assert {k: t[k] for k in layout.AXES} == {"world_size": 4, "attn_dp": 4, "attn_tp": 1, "ep": 4, "cp": 1}
    # DP attention without EP: experts sharded across the engine (expert TP), attention one replica per GPU
    t = layout.topology(_layout(_pool(dp_attention=2)), PRESET_120B, 2)
    assert (t["attn_dp"], t["attn_tp"], t["ep"]) == (2, 1, 1)
    assert t["source"] == "plan" and t["chosen"] == "x" and t["label"] == "TP2"


def test_without_a_planned_layout_the_preset_runs_and_says_so():
    for none in (None, {"chosen": None, "label": None, "pools": None}):
        t = layout.topology(none, PRESET_120B, 2)
        assert {k: t[k] for k in layout.AXES} == PRESET_120B and t["source"] == "preset"
    with pytest.raises(layout.NotDeployable, match="2 GPU"):
        layout.topology(None, PRESET_120B, 4)


def test_engine_copies_run_side_by_side_each_with_the_pools_topology():
    t = layout.topology(_layout(_pool(engines=2, gpus_per_engine=1, tp=1), label="TP1 x2"), PRESET_120B, 2)
    assert (t["copies"], t["world_size"], t["attn_tp"]) == (2, 1, 1)
    t = layout.topology(_layout(_pool(gpus=4, engines=2)), PRESET_120B, 4)
    assert (t["copies"], t["world_size"], t["attn_tp"]) == (2, 2, 2)
    assert layout.engine_gpus(_layout(_pool(gpus=4, engines=2)), 4) == 2 and layout.engine_gpus(None, 4) == 4
    with pytest.raises(layout.NotDeployable, match="spans 4 GPU"):
        layout.topology(_layout(_pool(gpus=4, engines=2)), PRESET_120B, 2)
    from infra.launcher import resin_app
    assert resin_app.copy_gpus(t, 4) == [[0, 1], [2, 3]] and resin_app.copy_gpus(None, 2) == [[0, 1]]
    argv = resin_app.router_argv(2, "/w")
    assert argv[argv.index("--port") + 1] == str(resin_app.PORT) and "c1=http://127.0.0.1:18102" in argv
    assert {"--require-all", "--exit-on-down"} <= set(argv) and argv[argv.index("--policy") + 1] == "least"


@pytest.mark.parametrize("pools,reason", [
    ([_pool(role="prefill", gpus=2), _pool(role="decode", gpus=2)], "prefill-decode disaggregation"),
    ([_pool(role="attention"), _pool(role="ffn")], "attention-FFN disaggregation"),
    ([_pool(pp=2)], "pipeline parallelism"),
    ([_pool(host_kv=True)], "host KV tier"),
    ([], "no pools"),
])
def test_a_layout_the_job_cannot_run_exactly_is_refused_with_the_reason(pools, reason):
    assert reason in layout.why_not(pools)
    with pytest.raises(layout.NotDeployable, match=reason):
        layout.topology(_layout(*pools) if pools else {"chosen": "x", "pools": []}, PRESET_120B, 2)


def test_a_layout_on_other_than_the_leased_gpus_is_refused():
    with pytest.raises(layout.NotDeployable, match="leased 4"):
        layout.topology(_layout(_pool()), PRESET_120B, 4)


# ---- the plan picks among layouts the engine can deploy (arc/planner) -------------------------------------------------
@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """gpt-oss-120b's config and size from this repository: asking Hugging Face on every run hit its rate limit (429)."""
    import json

    from arc.planner import model
    f = json.loads((Path(__file__).parent / "fixtures" / "gpt-oss-120b.json").read_text())
    live = model.load
    monkeypatch.setattr(model, "load", lambda repo, revision=None: (
        model.from_config(f["repo"], f["config"], f["weights_bytes"]) if repo == f["repo"] else live(repo, revision)))


def _plan(model: str, count: int) -> dict:
    from arc.planner import api
    return api.plan(api.PlanRequest(model=model, hardware={"gpu": "H200", "count": count}))


def test_the_plan_picks_only_layouts_the_engine_job_can_run_and_shows_the_best_it_cannot():
    p = _plan("openai/gpt-oss-120b", 2)
    cands = {c["id"]: c for c in p["candidates"]}
    for c in cands.values():  # the layout's own reasons first, then the registry's runner for one engine's GPUs
        assert (c["not_deployable"] is None) == c["deployable"]
        assert not c["deployable"] or layout.why_not(c["pools"]) is None
        assert c["deployable"] or c["not_deployable"] in (layout.why_not(c["pools"]), ) or \
            c["not_deployable"].startswith("no Resin registry runner")
    for role, pick in p["picks"].items():
        assert pick is None or cands[pick]["deployable"], role
    assert any(c["deployable"] for c in cands.values())
    best = p["best_overall"]  # the planner's overall pick (copies of a one-GPU engine) is shown, not dropped
    assert best and best["id"] in cands and not cands[best["id"]]["deployable"]
    assert best["reason"].startswith("not deployable yet: ") and best["instead"] == p["picks"]["slo"]
    assert isinstance(best["gain_pct"], float)
    assert all(not pl["host_kv"] for pl in cands[p["picks"]["slo"]]["pools"])
    host = [c for c in cands.values() if any(pl["host_kv"] for pl in c["pools"])]
    assert host and all(not c["deployable"] for c in host)  # the pools say which layouts keep KV in host memory


def test_a_plan_whose_best_layout_is_deployable_has_no_best_overall_note():
    p = _plan("openai/gpt-oss-20b", 1)
    assert p["best_overall"] is None and p["candidates"][0]["deployable"]


def test_a_model_without_a_resin_runner_keeps_the_planners_picks_and_marks_them():
    p = _plan("deepseek-ai/DeepSeek-V4.1-Flash", 8)
    assert p["picks"]["throughput"] and all(not c["deployable"] for c in p["candidates"])
    assert any("no Resin registry runner" in c["not_deployable"] for c in p["candidates"])
    assert p["best_overall"] is None  # nothing deployable to compare it with


def test_the_plans_summary_names_the_best_layout_the_engine_cannot_deploy_yet():
    from arc.orchestrator import _best_overall_text
    best = _plan("openai/gpt-oss-120b", 2)["best_overall"]
    text = _best_overall_text(best)
    assert text.startswith("; the best layout overall is 2x TP1 x2, predicted +") and \
        "not deployable yet: no Resin registry runner: Resin's gpt-oss-120b preset runs on 2 GPU(s), not 1" in text


def test_copies_of_a_one_gpu_preset_are_the_plans_pick_where_they_are_best():
    p = _plan("openai/gpt-oss-20b", 2)
    pick = next(c for c in p["candidates"] if c["id"] == p["picks"]["slo"])
    assert pick["label"] == "TP1 x2" and pick["deployable"] and p["best_overall"] is None


# ---- the worker on more than one GPU (infra/launcher/resin_worker.py) -------------------------------------------------
import sys  # noqa: E402
import threading  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))
import resin_worker  # noqa: E402


def test_one_gpu_is_the_default_topology_and_the_record_says_what_ran():
    assert resin_worker.topology({"engine": {}}) == {"world_size": 1, "attn_dp": 1, "attn_tp": 1, "ep": 1, "cp": 1}

    class Ran:  # resin.Parallelism's attributes, as groups.topology gives them
        world_size, attn_dp, attn_tp, ep, cp = 2, 1, 2, 1, 1
    eng = {"context": 131072, "max_batch": 128, "chunk": 8192, "gmu": 0.95, "draft_tokens": 0,
           "topology": {**PRESET_120B, "source": "plan", "chosen": "2x-h200-tp2-vllm", "label": "TP2"},
           "settings_source": {"max_batch": "preset", "chunk": "preset", "gmu": "preset"}}
    d = resin_worker.deployment(Ran, ["NVIDIA H200", "NVIDIA H200"], eng)
    assert {k: d[k] for k in layout.AXES} == PRESET_120B and d["expert_tp"] == 2
    assert d["chosen"] == "2x-h200-tp2-vllm" and d["source"] == "plan" and d["devices"] == ["NVIDIA H200"] * 2
    assert d["settings"]["max_batch"] == 128 and d["settings_source"]["gmu"] == "preset"


class _Control:
    """Two replica drivers' control plane: every collective is a barrier, and its operations must match."""

    def __init__(self):
        self.barrier, self.slots, self.log = threading.Barrier(2, timeout=10), [None, None], [[], []]

    def gather(self, rank, op, values=()):
        self.slots[rank] = (op, tuple(values))
        self.log[rank].append(op)
        self.barrier.wait()
        got = list(self.slots)
        self.barrier.wait()
        assert got[0][0] == got[1][0], f"drivers out of step: {got}"
        return [v for _, v in got]


class _Driver:
    """One attention replica's DistributedEngine, enough for decode_regime: has_work/step are collectives; a request
    yields nothing on its prefill step and a token on every step after."""

    def __init__(self, rank, control):
        self.rank, self.c, self.requests, self.submitted = rank, control, {}, 0
        self.worker = self

    def driver_vote(self, op, values=(), error=None):
        return self.c.gather(self.rank, op, values), [None, None]

    def submit(self, ids, sampling_params):
        self.submitted += 1
        lease = object()
        self.requests[lease] = {"left": sampling_params["max_output_tokens"], "prefilled": False}
        return lease

    def cancel(self, lease):
        self.requests.pop(lease, None)

    def has_work(self):
        return any(s[0] for s in self.c.gather(self.rank, "work", (bool(self.requests),)))

    def step(self):
        self.c.gather(self.rank, "phase")
        events = []
        for lease, r in list(self.requests.items()):
            if r["prefilled"]:
                events.append(lease)
                r["left"] -= 1
                if r["left"] <= 0:
                    self.requests.pop(lease)
            r["prefilled"] = True
        self.c.gather(self.rank, "commit")
        return events


def test_every_driver_takes_the_same_steps_and_only_rank_0_submits(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)  # no GPU here
    control = _Control()
    drivers = [_Driver(0, control), _Driver(1, control)]
    out, errors = {}, []

    def run(rank):  # the same config on every rank, as the job gives it; the profiler only on rank 0
        try:
            out[rank] = resin_worker.decode_regime(drivers[rank], lambda **kw: kw, [1, 2, 3], 4, steps_timed=5,
                                                   steps_prof=3, profile=True, lead=rank == 0)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            control.barrier.abort()

    class Profiler:  # no CUPTI here
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    import torch.profiler
    monkeypatch.setattr(torch.profiler, "profile", Profiler)
    monkeypatch.setattr(resin_worker, "kernel_table", lambda prof, steps, top=40: {"gpu_busy_ms": 0.0, "kernels": [],
                                                                                 "distinct_kernels": 9})
    threads = [threading.Thread(target=run, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors and not any(t.is_alive() for t in threads)
    assert control.log[0] == control.log[1]  # the same collectives in the same order: no driver waits on another
    assert drivers[0].submitted == 4 and drivers[1].submitted == 0
    assert out[0]["tokens_per_step"] == 4 and not drivers[0].requests and not drivers[1].requests


# ---- the job: the saved layout in, the topology and the preset's settings to the worker (resin_app, job) -------------
def test_engine_settings_come_from_the_preset_and_arc_engine_json_still_wins():
    from infra.launcher import resin_app
    topo = {**PRESET_120B, "source": "plan", "chosen": "x", "label": "TP2"}
    eng = resin_app.engine_config(131072, {"max_batch": 128, "chunk": 8192, "gmu": 0.95}, {}, {"chunk": 4096}, topo)
    assert (eng["max_batch"], eng["chunk"], eng["gmu"], eng["context"]) == (128, 4096, 0.95, 131072)
    assert eng["settings_source"] == {"max_batch": "preset", "chunk": "arc_engine.json", "gmu": "preset"}
    assert eng["topology"] == topo and eng["prefix_cache"] and eng["enable_overlap"]
    assert not {"max_batch", "chunk", "gmu"} & set(resin_app.DEFAULT_ENGINE)  # no constants for these


def _job(monkeypatch, tmp_path, layout_, count=2, ran=None, more=None, workload=None, out=None):
    """job_resin up to the Modal call, with the remote function replaced: what it was given, and its result."""
    import json as _json
    from contextlib import contextmanager

    from arc.spec import RunSpec
    from infra.launcher import job, resin_app
    seen = {}

    from arc.tests.test_detached import Spawned, quiet_apps

    class Remote:
        @staticmethod
        def remote(*a, **k):
            seen.update(args=a, kwargs=k)
            t = k["topology"]
            return {"deployment": {**{x: t[x] for x in layout.AXES}, **(ran or {})}, "tp": t["attn_tp"],
                    "points": [], "files": {}, **(out or {})}

        @staticmethod
        def spawn(*a, **k):
            return Spawned(Remote.remote(*a, **k))

    @contextmanager
    def run(**kw):
        class R:
            app_id = "ap-test"
        yield R
    monkeypatch.setattr(resin_app, "resin", Remote)
    monkeypatch.setattr(resin_app.app, "run", run)
    quiet_apps(monkeypatch)
    monkeypatch.setattr(job, "ROOT", tmp_path)
    monkeypatch.setattr(job, "HOME", tmp_path)  # a run's files: never the real ARC_HOME from a test
    for k in ("ARC_JOB_APP", "ARC_JOB_GPU", "ARC_JOB_TIMEOUT", "ARC_RESIN_SRC"):  # job._env sets them: undone after
        monkeypatch.setenv(k, "")
    (tmp_path / "src" / "engine").mkdir(parents=True)  # the job reads the registry of the checkout it measures
    (tmp_path / "src" / "engine" / "resin").symlink_to(registry.RESIN)
    # fast mode: these 60 s layout jobs are not the fixed benchmark, which the standard (default) mode is held to
    spec = RunSpec.model_validate({"model": "openai/gpt-oss-120b", "hardware": {"gpu": "H200", "count": count},
                                   "workload": workload or {"mode": "fast"}})
    res = job.job_resin("rid-test", spec, {"layout": layout_, "resin_src": str(tmp_path / "src"), "conc": [8],
                                           "duration_s": 60, "timeout_s": 600, **(more or {})})
    return seen, res, _json


def test_the_job_runs_the_saved_layout_and_fails_when_the_engine_ran_another(monkeypatch, tmp_path):
    seen, res, _ = _job(monkeypatch, tmp_path, _layout(_pool(ep=2), chosen="2x-h200-tp2-ep2-vllm", label="TP2+EP2"))
    t = seen["kwargs"]["topology"]
    assert (t["world_size"], t["attn_tp"], t["ep"], t["chosen"], t["source"]) == (2, 2, 2, "2x-h200-tp2-ep2-vllm", "plan")
    assert seen["kwargs"]["preset"] == {"max_batch": 128, "chunk": 8192, "gmu": 0.95}
    assert not res.get("error") and res["tp"] == 2
    _, res, _ = _job(monkeypatch, tmp_path / "b", _layout(_pool()), ran={"attn_tp": 1, "attn_dp": 2})
    assert "ran attn_dp 2, attn_tp 1" in res["error"]


def test_the_job_refuses_a_layout_it_cannot_run_before_any_modal_app(monkeypatch, tmp_path):
    seen, res, _ = _job(monkeypatch, tmp_path, _layout(_pool(role="prefill", gpus=1), _pool(role="decode", gpus=1),
                                                       label="PD 1P:1D"))
    assert not seen and "PD 1P:1D: prefill-decode disaggregation" in res["error"]
    seen, res, _ = _job(monkeypatch, tmp_path / "b", _layout(_pool(engines=2, gpus_per_engine=1, tp=1),
                                                             label="TP1 x2"))
    assert not seen and "gpt-oss-120b preset runs on 2 GPU(s), not 1" in res["error"]  # a copy is one GPU


def test_the_job_runs_copies_of_a_one_gpu_preset_and_checks_how_many_ran(monkeypatch, tmp_path):
    import infra.launcher.job as job
    monkeypatch.setattr(job, "_model_meta", lambda spec, rid, src=None: {  # gpt-oss-20b, as the registry gives it
        "repo": spec.model, "revision": None, "context": 131072,
        "resin": job.resin_runner("openai/gpt-oss-20b", "H200", 2)})
    monkeypatch.setattr(job, "resin_runner", lambda model, gpu, n, resin=None: registry.resin_runner("openai/gpt-oss-20b", gpu, n))
    seen, res, _ = _job(monkeypatch, tmp_path, _layout(_pool(engines=2, gpus_per_engine=1, tp=1), label="TP1 x2"),
                        ran={"copies": 2})
    t = seen["kwargs"]["topology"]
    assert (t["copies"], t["world_size"]) == (2, 1) and seen["args"][0] == "gpt-oss-20b" and not res.get("error")
    _, res, _ = _job(monkeypatch, tmp_path / "b", _layout(_pool(engines=2, gpus_per_engine=1, tp=1), label="TP1 x2"),
                     ran={"copies": 1})
    assert "ran copies 1" in res["error"]


def test_a_short_search_point_cuts_a_timestamp_replay_and_a_full_measurement_does_not(monkeypatch, tmp_path):
    from arc.spec import RunSpec
    rows = "".join(f'{{"timestamp": {i * 1000}, "input_length": 8, "output_length": 8}}\n' for i in range(900))
    wl = {"kind": "trace", "trace_jsonl": rows, "trace_name": "t", "arrival": "timestamps"}
    real = RunSpec.model_validate
    monkeypatch.setattr(RunSpec, "model_validate", classmethod(lambda cls, d: real({**d, "workload": wl})))
    seen, res, _ = _job(monkeypatch, tmp_path, None, more={"search": {"rep": 0}})
    assert not res.get("error") and seen["args"][9]["duration_s"] == 60  # the point's own length
    seen, _, _ = _job(monkeypatch, tmp_path / "b", None)
    assert seen["args"][9]["duration_s"] is None  # the whole trace


def test_without_a_saved_layout_the_job_runs_the_preset(monkeypatch, tmp_path):
    seen, res, _ = _job(monkeypatch, tmp_path, None)
    t = seen["kwargs"]["topology"]
    assert t["source"] == "preset" and (t["world_size"], t["attn_tp"]) == (2, 2) and not res.get("error")


# ---- time accounting: the floors of the engine that was measured ------------------------------------------------------
def test_step_floors_use_the_gpus_of_the_measured_engine_copy():
    from arc.orchestrator import step_gpus
    assert step_gpus({"deployment": {"world_size": 1, "copies": 2}}, 2) == 1  # copy 0 is one GPU of the two
    assert step_gpus({"deployment": {"world_size": 2}}, 2) == 2
    assert step_gpus({}, 4) == 4  # a result with no record (a mock, an older run): the run's GPUs


def test_picks_fall_back_to_every_layout_when_no_deployable_one_has_a_healthy_point():
    from types import SimpleNamespace as NS

    from arc.planner import search
    sick, well = NS(kv_ok=False, ttft_s=99.0), NS(kv_ok=True, ttft_s=1.0)
    pts = [(NS(id="a"), sick, None), (NS(id="b"), well, None)]
    assert search._deployable_points(pts, {"b": "copies"}) == pts  # "a" deploys but never serves healthily
    assert search._deployable_points(pts, {"a": "host KV"}) == [pts[1]]
    assert search._deployable_points(pts, {}) == pts
