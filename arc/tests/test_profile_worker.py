"""The engine side of the profile phase, with a stand-in engine (CPU): every scenario kind runs, windows go where the plan
says, every request is cancelled, a failing scenario is recorded and the next one still runs."""
from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))
import profile_worker as W  # noqa: E402


class Tok:
    def encode(self, text):
        return types.SimpleNamespace(ids=[ord(c) % 50 for c in text])


class Lease:
    def __init__(self, rid, prompt, out):
        self.request_id, self.left_prompt, self.left_out = rid, prompt, out


class Engine:
    """Reads `chunk` prompt tokens per step for one request at a time, then every request emits one token per step."""

    def __init__(self, chunk=100, delay=0.0):
        self.delay = delay
        self.chunk, self.leases, self.cancelled, self.next, self.steps, self.cleared = chunk, [], [], 0, 0, 0
        self.local = self

    def submit(self, ids, sampling_params):
        self.next += 1
        lease = Lease(self.next, len(ids), sampling_params.max_output_tokens)
        self.leases.append(lease)
        return lease

    def step(self):
        if self.delay:
            time.sleep(self.delay)
        self.steps += 1
        reading = [x for x in self.leases if x.left_prompt > 0]
        if reading:
            reading[0].left_prompt -= self.chunk
            if reading[0].left_prompt > 0:
                return []
            reading[0].left_out -= 1
            rid = reading[0].request_id
            self.leases = [x for x in self.leases if x.left_out > 0]  # a 1-token request ends with its prompt
            return [types.SimpleNamespace(request_id=rid)]
        events = []
        for x in self.leases:
            x.left_out -= 1
            events.append(types.SimpleNamespace(request_id=x.request_id))
        self.leases = [x for x in self.leases if x.left_out > 0]
        return events

    def has_work(self):
        return bool(self.leases)

    def cancel(self, lease):
        self.cancelled.append(lease.request_id)
        self.leases = [x for x in self.leases if x is not lease]

    def clear_prefix_cache(self):
        self.cleared += 1

    # the engine's own memory and counters, as Resin reports them (cache_layout, cache_free_parent_count, runner metrics)
    free_parents = None
    cache_layout = None

    @property
    def cache_free_parent_count(self):
        return self.free_parents

    def metrics_snapshot(self):
        rows = self.steps
        runner = types.SimpleNamespace(as_dict=lambda: {"spec_draft_tokens": 5 * rows, "spec_accepted_tokens": 3 * rows,
                                                        "spec_verify_rows": rows, "forward_execution_seconds": {"decode": 0.01 * rows},
                                                        "cuda_graph_passes": {"decode": rows}})
        return types.SimpleNamespace(runner=runner)


@pytest.fixture
def windows(monkeypatch):
    seen = []
    fake = types.SimpleNamespace(window=lambda folder, k, world, fn, meta: seen.append((k, meta)) or {**meta, **fn(), "k": k})
    monkeypatch.setitem(sys.modules, "profile_recorder", fake)
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None)))
    return seen


def params(**kw):
    return types.SimpleNamespace(**kw)


def scen(id_, kind, batch, prompt, **more):
    return {"id": id_, "kind": kind, "batch": batch, "prompt_tokens": prompt, **more}


def run(engine, scenarios, tmp_path, lead=True, driver=0, drivers=1, site_steps=0):
    return W.run(engine, params, Tok(), scenarios, str(tmp_path), 1, lead, lambda e, flag: flag, lambda e: e, steps=7,
                 driver=driver, drivers=drivers, site_steps=site_steps)


def test_every_kind_runs_and_leaves_no_request_behind(tmp_path, windows):
    e = Engine()
    recs = run(e, [scen("D1", "decode", 2, 300), scen("P2", "prefill", 1, 1000, windows=3, chunk=100),
                   scen("M1", "mixed", 2, 800, chunk=100), scen("Q1", "queue", 4, 120),
                   scen("T1", "decode", 1, 300, same_as="D1")],
               tmp_path)
    assert [r["scenario"]["id"] for r in recs] == ["D1", "P2", "M1", "Q1", "T1"]
    assert not any(r.get("error") for r in recs), [r.get("error") for r in recs]
    assert not e.leases  # everything cancelled or finished
    d1, p2, m1, q1, t1 = recs
    assert d1["windows"][0]["steps"] == 7 and d1["windows"][0]["events"] == 14  # both requests decode in every step
    assert [w["step_index"] for w in p2["windows"]] == [1, 5, 8]  # early, middle, late of about 10 steps
    assert all(w["steps"] == 1 for w in p2["windows"])
    assert m1["windows"][0]["steps"] == 6 and m1["windows"][0]["settle_steps"] == 1  # 7 steps of the read, 1 settles
    assert q1["time_to_first_token_s"]["n"] == 4 and not q1["windows"]
    assert t1["same_as"] == "D1" and not t1["windows"]
    assert (tmp_path / "records.json").exists()
    assert e.cleared == 4  # the prefix cache is cleared after every scenario that ran


def test_a_failing_scenario_is_recorded_and_the_next_still_runs(tmp_path, windows):
    e = Engine()
    real = e.submit
    calls = {"n": 0}

    def flaky(ids, sampling_params):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("out of pages")
        return real(ids, sampling_params)

    e.submit = flaky
    recs = run(e, [scen("D1", "decode", 1, 300), scen("D3", "decode", 2, 300)], tmp_path)
    assert "out of pages" in recs[0]["error"]
    assert not recs[1].get("error") and recs[1]["windows"]


def test_other_drivers_take_the_same_steps_and_record_nothing(tmp_path, windows):
    e = Engine()
    out = run(e, [scen("D1", "decode", 1, 300)], tmp_path, lead=False, driver=1, drivers=4)
    assert out == [] and windows == [] and e.leases == [] and e.next == 0  # 1 user: replica 0 takes it


def test_every_replica_submits_its_share_of_the_requests(tmp_path, windows):
    assert [W.share(64, d, 4) for d in range(4)] == [16, 16, 16, 16]
    assert [W.share(6, d, 4) for d in range(4)] == [2, 2, 1, 1]
    assert sum(W.share(1, d, 4) for d in range(4)) == 1
    for driver in range(4):
        e = Engine()
        (tmp_path / str(driver)).mkdir()
        run(e, [scen("D3", "decode", 64, 120)], tmp_path / str(driver), lead=driver == 0, driver=driver, drivers=4)
        assert e.next == 16  # each replica 16 of 64, not all 64 on the lead


def test_prompts_are_the_asked_length_and_differ_per_request():
    a, b = W.prompt_ids(Tok(), 5000, 1), W.prompt_ids(Tok(), 5000, 2)
    assert len(a) == len(b) == 5000 and a[:12] != b[:12]


def test_a_scenario_that_runs_out_of_time_says_how_far_it_got(tmp_path, windows):
    e = Engine(chunk=1, delay=0.001)  # one prompt token per millisecond: far too slow for 10,000 tokens
    recs = W.run(e, params, Tok(), [scen("D4", "decode", 2, 5000), scen("D1", "decode", 1, 3)], str(tmp_path), 1, True,
                 lambda e, flag: flag, lambda e: e, steps=3, limit_s=0.05)
    assert "0 of 2 requests had a first token" in recs[0]["not_finished"] and not recs[0]["windows"]
    assert recs[1]["windows"] and not e.leases


def test_the_job_holds_each_window_s_slowest_gpu_to_the_roofline_row(tmp_path):
    import json as _json

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from infra.launcher import job

    roof = tmp_path / "roofline.json"
    roof.write_text(_json.dumps({"schema": "arc.roofline/1", "rows": [
        {"id": "CP4/decode/1", "split": {"attn_dp": 1, "cp": 4, "tp": 1, "chunk": 4096}, "phase": "decode", "users": 1,
         "bounds_ms": {"memory": {"value": 3.0}, "network": {"value": 0.1}, "compute": {"value": 0.1}}}]}))
    ranks = [{"rank": r, "kernels": 10, "busy_ms": b, "gap_ms": 1.0,
              "ms_per_step": {"MoE experts (Humming)": b, "messages between GPUs (NCCL)": 0.5}} for r, b in ((0, 4.0), (1, 5.0))]
    rec = {"scenario": {"id": "D1", "kind": "decode", "batch": 1, "prompt_tokens": 512},
           "windows": [{"k": 0, "recorded": {"ranks": ranks}}]}
    split = {"attn_dp": 1, "cp": 4, "tp": 1, "chunk": 4096}
    (w,) = job._profile_limits(rec, roof, split)
    assert w["rank"] == 1 and w["limits_row"] == "CP4/decode/1"  # the slowest GPU sets the step
    assert {r["limit_row"]: r["lost_ms"] for r in w["rows"]} == {"memory": 2.0, "network": 0.4, "none": 1.0}
    (w,) = job._profile_limits(rec, roof, {**split, "chunk": 2048})
    assert w["limits_row"] is None and "has no row" in w["why_no_limit"]
    assert all(r["limit"] == "not calculated" for r in w["rows"])
    rec["windows"] = [{"k": 1, "recorded": {"ranks": [{"rank": 0, "kernels": 0}]}}]
    assert "no GPU recorded" in job._profile_limits(rec, roof, split)[0]["not_measured"]


def test_the_profilers_record_only_inside_the_window():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import importlib.util

    spec = importlib.util.spec_from_file_location("ra_tools", Path(__file__).resolve().parents[2] / "infra" / "launcher" /
                                                  "resin_app.py")
    text = spec.loader.get_source("ra_tools")
    # tool_argv lives in resin_app, which builds a Modal image on import: read the function's source and run it alone
    start, end = text.index("def tool_argv("), text.index("def tool_outputs")
    ns: dict = {"sys": sys, "LIB": str(Path(__file__).resolve().parents[1])}  # LIB holds profile_phase in the image
    exec(text[start:end], ns)
    nsys = ns["tool_argv"]("nsys", "/f")
    assert "--capture-range=cudaProfilerApi" in nsys and "--cuda-graph-trace=node" in nsys
    nsys_m = ns["tool_argv"]("nsys-metrics", "/f")
    assert "--gpu-metrics-devices=all" in nsys_m and "--capture-range=cudaProfilerApi" in nsys_m
    ncu = ns["tool_argv"]("ncu", "/f")
    assert ncu[ncu.index("--profile-from-start") + 1] == "off" and ncu[ncu.index("--clock-control") + 1] == "none"
    assert ncu[ncu.index("--devices") + 1] == "0"  # one GPU's kernels first
    graph = ns["tool_argv"]("ncu-graph", "/f")
    assert graph[graph.index("--graph-profiling") + 1] == "graph" and "--kernel-name" not in graph
    assert "--kernel-name" not in ncu  # no model's kernel names built in
    picked = ns["tool_argv"]("ncu", "/f", "regex:gemm")
    assert picked[picked.index("--kernel-name") + 1] == "regex:gemm"
    assert picked[picked.index("--kernel-name-base") + 1] == "demangled"  # the whole name, as the recorder sees it
    one = ns["tool_argv"]("ncu-metrics", "/f")
    from arc import profile_phase as P

    assert "--section" not in one and one[one.index("--metrics") + 1] == ",".join(P.NCU_METRICS)
    assert one[one.index("--graph-profiling") + 1] == "node" and "--launch-count" not in one  # every node in the window
    assert P.NCU_METRICS[:3] == ("gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum")  # one pass
    assert not set(P.NCU_METRICS) & set(P.NCU_TENSOR_METRICS)  # the 3-pass counters stay out of the default
    ten = ns["tool_argv"]("ncu-tensor", "/f")
    assert ten[ten.index("--metrics") + 1] == ",".join(P.NCU_TENSOR_METRICS)
    assert ns["tool_argv"](None, "/f") == []
    with pytest.raises(ValueError):
        ns["tool_argv"]("perf", "/f")


class Layout:
    """One parent per 1,000 tokens of context, per request."""

    def estimated_parent_count(self, contexts):
        return sum(-(-c // 1000) for c in contexts)


def test_a_batch_is_fitted_to_the_free_cache_and_the_record_says_so(tmp_path, windows):
    e = Engine()
    e.cache_layout, e.free_parents = Layout(), 400  # 400 parents: 3 requests of 102,048 tokens (103 parents each)
    (rec,) = run(e, [scen("D4", "decode", 8, 100_000)], tmp_path)
    assert rec["batch_on_this_replica"]["asked"] == 8 and rec["batch_on_this_replica"]["ran"] == 3
    assert "holds 3 of 8" in rec["batch_on_this_replica"]["why"]
    assert rec["windows"][0]["events"] == 3 * 7  # 3 requests decode in each of the 7 steps
    e = Engine()
    e.cache_layout, e.free_parents = Layout(), 10_000
    (rec,) = run(e, [scen("D4", "decode", 8, 100_000)], tmp_path)
    assert rec["batch_on_this_replica"] == {"asked": 8, "ran": 8, "why": None}


def test_each_window_records_the_runner_counters_and_its_acceptance_length(tmp_path, windows):
    (rec,) = run(Engine(), [scen("D1", "decode", 1, 300)], tmp_path)
    c = rec["windows"][0]["counters"]
    assert c["spec_verify_rows"] == 7 and c["spec_accepted_tokens"] == 21 and c["cuda_graph_passes:decode"] == 7
    assert rec["windows"][0]["acceptance_length"] == pytest.approx(4.0)  # 1 + 21 / 7
    assert W.acceptance({}) is None


def test_prompt_windows_follow_the_engines_own_chunk(tmp_path, windows):
    e = Engine(chunk=8192)
    (rec,) = run(e, [scen("P2", "prefill", 1, 100_000, windows=3, chunk=8192)], tmp_path)
    assert [w["step_index"] for w in rec["windows"]] == [2, 6, 10]  # 13 steps of 8,192 tokens
    assert rec["steps_taken"] == 13


def test_the_mixed_window_is_no_longer_than_the_long_prompts_read(tmp_path, windows):
    (rec,) = run(Engine(chunk=8192), [scen("M1", "mixed", 2, 30_000, chunk=8192)], tmp_path)
    assert rec["windows"][0]["steps"] == 3  # ceil(30,000 / 8,192) = 4 steps of the read, one of them settles


def test_the_job_writes_its_records_where_the_ledger_line_says(tmp_path, monkeypatch):
    """Records go under the app's home (ledger.ROOT, ARC_HOME), not under whichever checkout runs the job."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from arc import ledger
    from infra.launcher import job

    home = tmp_path / "home"
    monkeypatch.setattr(ledger, "ROOT", home)
    seen = {}

    def fake_resin(rid, spec, p):
        seen.update(p)
        recs = [{"scenario": sc, "windows": []} for sc in p["profile_phase"]["scenarios"]]
        return {"app_id": "ap-test", "deployment": {"attn_dp": 1, "cp": 4, "attn_tp": 1, "ep": 4},
                "profile_phase": {"records": recs, "windows": []}}

    monkeypatch.setattr(job, "job_resin", fake_resin)
    out = job.job_profile("r1", None, {"job": "A", "tag": "t", "context": 131072, "max_batch": 32, "loads": [16]})
    d = home / "runs" / "r1" / "profile" / "t"
    assert sorted(p.name for p in d.glob("D*.json")) == ["D1.json", "D2.json", "D3-16.json", "D3.json", "D4.json"]
    line = [x for x in ledger.read("r1", "profile")][0]
    assert (home / line["file"]).exists() and line["file"].startswith("runs/r1/profile/t/")
    assert seen["profile_phase"]["scenarios"][0]["id"] == "D1" and out["records"]


def test_a_decode_scenario_adds_a_sites_window_after_its_graphed_window(tmp_path, windows):
    (rec,) = run(Engine(), [scen("D1", "decode", 1, 300)], tmp_path, site_steps=2)
    assert [m["what"] for _, m in windows] == ["decode", "sites: decode with CUDA graphs off"]
    assert windows[1][1]["eager"] is True and windows[1][1]["pairs_with"] == 0
    assert len(rec["windows"]) == 1 and rec["sites_window"]["steps"] == 2  # never among the timed windows
    (rec,) = run(Engine(), [scen("P2", "prefill", 1, 1000, windows=1, chunk=100)], tmp_path, site_steps=2)
    assert "sites_window" not in rec  # decode only


def test_the_analysis_joins_sites_to_the_graphed_window_with_the_guard(tmp_path):
    import gzip
    import json

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from arc import profile_phase as P
    from arc.tests.test_profile_phase import _trace

    text = (Path(__file__).resolve().parents[2] / "infra" / "launcher" / "resin_app.py").read_text()
    ns: dict = {"sys": sys, "LIB": str(Path(__file__).resolve().parents[1]), "json": json, "Path": Path}
    exec(text[text.index("def sites_window("):text.index("def profile_analysis(")], ns)
    f = tmp_path
    (f / "meta_0.json").write_text(json.dumps({"k": 0, "steps": 2}))
    names = ["_fake_quant_kernel", "_dequant_weight_kernel", "nvjet_sm90_tst_64x32", "softmax_kernel"]
    kern = [[0, 1, 0, 7]] * 2 + [[0, 1, 1, 7]] * 2 + [[0, 1, 2, 7]] * 4 + [[0, 1, 3, 7]] * 6
    with gzip.open(f / "prof_0_rank0.json.gz", "wt") as fh:
        json.dump({"names": names, "kernels": kern}, fh)
    with gzip.open(f / "sites_1_rank0.json.gz", "wt") as fh:
        json.dump({**P.sites_from_trace(_trace()), "graphs_switched_off": True}, fh)
    (rank0, rank1) = ns["sites_window"](str(f), 1, 2, {"k": 1, "steps": 1, "eager": True, "pairs_with": 0})
    assert {k["name"] for k in rank0["kernels"]} == {"_fake_quant_kernel", "_dequant_weight_kernel", "nvjet_sm90_tst_64x32"}
    assert [u["name"] for u in rank0["unattributed"]] == ["softmax_kernel"] and rank0["graphs_switched_off"] is True
    assert rank1 == {"rank": 1, "missing": "no file"}


def test_a_sites_window_tells_every_rank_to_switch_graphs_off(tmp_path):
    import importlib

    R = importlib.import_module("profile_recorder")
    for name in ("ready_0_0", "stopped_0_0", "ready_1_0", "stopped_1_0"):
        (tmp_path / name).touch()
    R.window(str(tmp_path), 0, 1, lambda: {"steps": 1}, {"what": "decode"})
    R.window(str(tmp_path), 1, 1, lambda: {"steps": 1}, {"what": "sites", "eager": True})
    assert not (tmp_path / "eager_0").exists() and (tmp_path / "eager_1").exists()


def test_a_drill_down_runs_some_scenarios_at_a_stated_batch(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from arc import ledger
    from infra.launcher import job

    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    seen = {}

    def fake_resin(rid, spec, p):
        seen.update(p["profile_phase"])
        return {"app_id": "ap-test", "profile_phase": {"records": [], "windows": []}}

    monkeypatch.setattr(job, "job_resin", fake_resin)
    base = {"job": "A", "tag": "t", "context": 131072, "max_batch": 32, "ncu_kernels": "regex:x", "site_steps": 2}
    job.job_profile("r1", None, {**base, "only": ["D4"], "batch": {"D4": 10}})
    (d4,) = seen["scenarios"]
    assert d4["id"] == "D4" and d4["batch"] == 10 and d4["planned_batch"] == 32 and d4["batch_set_by_job"]
    assert seen["ncu_kernels"] == "regex:x" and seen["site_steps"] == 2  # reach the container
    with pytest.raises(ValueError, match="not in job A's plan"):
        job.job_profile("r1", None, {**base, "only": ["P2"]})
    with pytest.raises(ValueError, match="not among this job's scenarios"):
        job.job_profile("r1", None, {**base, "only": ["D1"], "batch": {"D4": 10}})
    with pytest.raises(ValueError, match="outside"):
        job.job_profile("r1", None, {**base, "batch": {"D4": 64}})


def test_the_host_sampler_names_what_the_main_thread_runs():
    import importlib

    R = importlib.import_module("profile_recorder")

    def busy_host_work(seconds):
        t = time.time()
        while time.time() - t < seconds:
            sum(range(1000))

    s = R._HostSampler(500)
    busy_host_work(0.3)
    out = s.stop()
    assert out["hz"] == 500 and len(out["samples"]) > 20
    top = [st for st in out["stacks"] if any("busy_host_work" in f for f in st)]
    assert top and top[0][0].endswith(":busy_host_work") or top[0][1].endswith(":busy_host_work")
    assert R._frame("/x/site-packages/resin/backend/cuda/runner.py", "step") == "resin/backend/cuda/runner.py:step"
    assert R._frame("/x/lib/python3.12/threading.py", "run") == "python3.12/threading.py:run"


def test_the_analysis_adds_the_idle_split_and_the_host_stacks_to_each_gpu(tmp_path):
    import gzip
    import json
    import os

    text = (Path(__file__).resolve().parents[2] / "infra" / "launcher" / "resin_app.py").read_text()
    start = text.index("def sites_window(")
    end = text.index("@app.function", text.index("def profile_analysis("))
    ns: dict = {"sys": sys, "LIB": str(Path(__file__).resolve().parents[1]), "json": json, "Path": Path, "os": os}
    exec(text[start:end], ns)
    ms = 1_000_000
    (tmp_path / "meta_0.json").write_text(json.dumps({"k": 0, "steps": 2}))
    with gzip.open(tmp_path / "prof_0_rank0.json.gz", "wt") as f:
        json.dump({"names": ["_k1_main"], "kernels": [[0, ms, 0, 7, 1], [5 * ms, ms, 0, 7, 2]], "launches": [[4 * ms, 2]],
                   "host_calls": {}, "started": 0, "stopped": 1}, f)
    with gzip.open(tmp_path / "host_0_rank0.json.gz", "wt") as f:
        json.dump({"hz": 500, "samples": [[2 * ms, 0, 0], [3 * ms, 0, 0], [5 * ms + 10, 0, 1]],
                   "stacks": [["resin/scheduler.py:plan"], ["resin/engine.py:step"]]}, f)
    (w,) = ns["profile_analysis"](str(tmp_path), 1)["windows"]
    r0 = w["ranks"][0]
    assert r0["idle_split"]["before_launch_ms_per_step"] == 1.5 and r0["idle_split"]["launched_not_started_ms_per_step"] == 0.5
    assert r0["host_during_idle"]["samples_in_idle"] == 2 and r0["host_during_idle"]["stacks"][0]["frames"] == ["resin/scheduler.py:plan"]


def test_a_timed_window_settles_one_step_that_is_recorded_but_not_counted(tmp_path, windows):
    (rec,) = run(Engine(), [scen("D1", "decode", 1, 300)], tmp_path)
    w = rec["windows"][0]
    assert w["steps"] == 7 and w["settle_steps"] == 1 and len(w["settle_step_ms"]) == 1 and len(w["step_ms"]) == 7
    assert w["trim_before_ns"] <= time.time_ns() and w["counters"]["spec_verify_rows"] == 7  # counted steps only


def test_a_mixed_scenario_keeps_the_fit_of_its_replies_and_of_its_long_prompt(tmp_path, windows):
    e = Engine(chunk=8192)
    e.cache_layout, e.free_parents = Layout(), 10_000
    (rec,) = run(e, [scen("M1", "mixed", 2, 30_000, chunk=8192)], tmp_path)
    assert rec["batch_on_this_replica"] == {"asked": 2, "ran": 2, "why": None}  # the replies
    assert rec["fits"]["long_prompt"] == {"asked": 1, "ran": 1, "why": None}


def test_variants_run_each_scenario_again_with_its_switch_set_for_the_windows(tmp_path, monkeypatch, windows):
    import importlib.util
    import os

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from arc import ledger
    from infra.launcher import job

    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    seen = {}
    monkeypatch.setattr(job, "job_resin", lambda rid, spec, p: seen.update(p["profile_phase"]) or
                        {"profile_phase": {"records": [], "windows": []}})
    job.job_profile("r1", None, {"job": "B", "tag": "t", "context": 131072, "max_batch": 32, "only": ["P2"],
                                 "variants": [{"suffix": "far", "env": {"RESIN_INKLING_FAR_LOOP": "1"}}]})
    assert [s["id"] for s in seen["scenarios"]] == ["P2", "P2@far"]
    assert seen["scenarios"][1]["env"] == {"RESIN_INKLING_FAR_LOOP": "1"} and "env" not in seen["scenarios"][0]
    with pytest.raises(ValueError, match="suffix and env"):
        job.job_profile("r1", None, {"job": "B", "tag": "t", "context": 131072, "max_batch": 32, "variants": [{"suffix": "x"}]})
    (plain, far) = run(Engine(), [scen("D1", "decode", 1, 300), scen("D1@far", "decode", 1, 300, env={"X_SWITCH": "1"})],
                       tmp_path)
    assert "env" not in windows[0][1] and windows[1][1]["env"] == {"X_SWITCH": "1"}
    assert "captured before the variant" in far["variant_note"] and "variant_note" not in plain
    spec = importlib.util.spec_from_file_location(  # the real recorder: the fixture put a stand-in under its name
        "recorder_real", Path(__file__).resolve().parents[2] / "infra" / "launcher" / "profile_recorder.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    monkeypatch.setenv("X_KEEP", "old")
    (tmp_path / "env_3.json").write_text('{"X_SWITCH": "1", "X_KEEP": "new"}')
    old = R._apply_env(str(tmp_path), 3)
    assert os.environ["X_SWITCH"] == "1" and os.environ["X_KEEP"] == "new"
    R._restore_env(old)
    assert "X_SWITCH" not in os.environ and os.environ["X_KEEP"] == "old"
    assert R._apply_env(str(tmp_path), 4) is None


def test_benchmark_prompts_are_used_in_turn_and_every_record_names_its_source(tmp_path, windows):
    import json

    f = tmp_path / "prompts.json"
    f.write_text(json.dumps({"targets": {"300": [
        {"ids": [7] * 300, "kind": "exact first turn", "conversation": "c1", "turn": 0, "built": 300, "trace_in": 301},
        {"ids": [8] * 290, "kind": "replies approximate (deltas_with_responses)", "conversation": "c2", "turn": 3,
         "built": 290, "trace_in": 288}]}}))
    e = Engine()
    seen = []
    real = e.submit
    e.submit = lambda ids, sampling_params: seen.append(list(ids)) or real(ids, sampling_params=sampling_params)
    (d1, d4) = W.run(e, params, Tok(), [scen("D1", "decode", 2, 300), scen("D4", "decode", 1, 5000)], str(tmp_path), 1,
                     True, lambda e, flag: flag, lambda e: e, steps=3, prompt_file=str(f))
    assert seen[0] == [7] * 300 and seen[1] == [8] * 290  # the file's picks, in turn
    src = d1["prompt_source"]["requests"]["requests"]
    assert [s["kind"] for s in src] == ["exact first turn", "replies approximate (deltas_with_responses)"]
    assert d4["prompt_source"]["requests"]["requests"][0]["kind"] == "repeated English text"  # no pick of that length


def test_the_job_asks_the_prompt_step_for_every_length_and_count_it_needs(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from arc import ledger
    from infra.launcher import agentx_prompts_app, job

    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    asked, seen = {}, {}
    monkeypatch.setattr(agentx_prompts_app, "prompt_file", lambda repo, rev, ctx, targets: asked.update(
        repo=repo, targets=targets) or {"rc": 0, "file": "/results/prompts/agentx/x.json", "sha256": "ab", "info": {}})
    monkeypatch.setattr(job, "job_resin", lambda rid, spec, p: seen.update(p["profile_phase"]) or
                        {"profile_phase": {"records": [], "windows": []}})
    base = {"spec": {"model": "m/x"}, "tag": "t", "context": 131072, "max_batch": 32, "prompts": "agentx"}
    out = job.job_profile("r1", None, {**base, "job": "C"})  # M1 (4 replies + one long prompt), Q1 (64 short), T1
    assert asked["repo"] == "m/x" and {t["tokens"]: t["n"] for t in asked["targets"]} == {512: 64, 100_000: 1}
    assert seen["prompt_file"] == "/results/prompts/agentx/x.json" and out["prompts"]["sha256"] == "ab"
    monkeypatch.setattr(agentx_prompts_app, "prompt_file", lambda *a: {"rc": 1, "log": "boom"})
    with pytest.raises(RuntimeError, match="benchmark-prompt step failed"):
        job.job_profile("r1", None, {**base, "job": "C"})


def test_a_drill_down_runs_one_scenario_at_several_shapes_in_one_engine(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from arc import ledger
    from infra.launcher import job

    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    seen = {}
    monkeypatch.setattr(job, "job_resin", lambda rid, spec, p: seen.update(p["profile_phase"]) or
                        {"profile_phase": {"records": [], "windows": []}})
    base = {"job": "A", "tag": "t", "context": 131072, "max_batch": 32, "only": ["D4"]}
    job.job_profile("r1", None, {**base, "shapes": {"D4": [{"batch": 19}, {"batch": 10}, {"batch": 19, "prompt_tokens": 50_000}]}})
    got = [(s["id"], s["batch"], s["prompt_tokens"]) for s in seen["scenarios"]]
    assert got == [("D4@b19", 19, 100_000), ("D4@b10", 10, 100_000), ("D4@b19p50000", 19, 50_000)]
    assert all(s["planned_batch"] == 32 and s["shape_set_by_job"] for s in seen["scenarios"])
    with pytest.raises(ValueError, match="outside"):
        job.job_profile("r1", None, {**base, "shapes": {"D4": [{"batch": 40}]}})


def test_a_prompt_read_can_run_with_one_window(tmp_path, monkeypatch):
    """P-ncu-metrics: one prompt-reading step under ncu (the read's middle), not P2's three."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from arc import ledger
    from infra.launcher import job

    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    seen = {}
    monkeypatch.setattr(job, "job_resin", lambda rid, spec, p: seen.update(p["profile_phase"]) or
                        {"profile_phase": {"records": [], "windows": []}})
    base = {"job": "B", "tag": "t", "context": 131072, "max_batch": 32, "only": ["P2"]}
    job.job_profile("r1", None, {**base, "windows": {"P2": 1}})
    (p2,) = seen["scenarios"]
    assert (p2["id"], p2["windows"], p2["planned_windows"], p2["windows_set_by_job"]) == ("P2", 1, 3, True)
    with pytest.raises(ValueError, match="not a prompt-reading scenario"):
        job.job_profile("r1", None, {**base, "only": None, "job": "A", "windows": {"D1": 1}})
    with pytest.raises(ValueError, match="outside"):
        job.job_profile("r1", None, {**base, "windows": {"P2": 0}})


def test_a_variants_prompt_read_takes_one_uncounted_step_with_its_switch_before_the_first_timed_window(tmp_path, windows):
    """Inkling run 3: the first window of P2@release-farloop paid its kernel's first-call compile (695 ms of GPU idle)."""
    (plain, far) = run(Engine(), [scen("P2", "prefill", 1, 1000, windows=3, chunk=100),
                                  scen("P2@far", "prefill", 1, 1000, windows=3, chunk=100, env={"X_SWITCH": "1"})], tmp_path)
    assert [w["step_index"] for w in far["windows"]] == [w["step_index"] for w in plain["windows"]] == [1, 5, 8]
    (warm,) = far["warm_windows"]
    assert warm["warm"] and warm["step_index"] == 0 and warm["env"] == {"X_SWITCH": "1"} and warm["steps"] == 1
    assert "warm_windows" not in plain and not any(m.get("warm") for _, m in windows[:3])
    assert [m.get("warm", False) for _, m in windows[3:]] == [True, False, False, False]  # before its first timed window
    (short,) = run(Engine(), [scen("P1@far", "prefill", 1, 100, windows=1, chunk=100, env={"X_SWITCH": "1"})], tmp_path)
    assert "warm_windows" not in short and short["warm_up"].startswith("none")


def test_a_tool_job_whose_kernels_have_no_numbers_fails_or_is_partial_never_done(tmp_path, monkeypatch):
    """Inkling run 3's D-ncu-tensor: ncu could not allocate its replay backup and left its one kernel with NaN; the job
    counted as done. Now nothing measured fails, some measured is partial, and the NaN rows never reach kernels.json."""
    import json as J
    import math

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from arc import ledger
    from infra.launcher import job

    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    nan = float("nan")
    good = {"name": "k_good", "launches": 1, "duration_ns": 1000.0, "tensor_ops_bf16": 5.0}
    bad = {"name": "vectorized_elementwise_kernel<2, CUDAFunctorOnSelf_add<long>>", "launches": 1, "duration_ns": nan,
           "tensor_ops_bf16": nan}
    logs = {"nsight-compute.log": "04:41:01.154|err:50| python | cuda_context_state>> Allocation failed!\nok line"}

    def outcome(kernels, tag):
        monkeypatch.setattr(job, "job_resin", lambda rid, spec, p: {"profile_phase": {"records": [], "windows": [], "tool_outputs": {
            "tool": "ncu-tensor", "kernels": kernels, "ncu_logs": logs}}})
        out = job.job_profile("r1", None, {"job": "D", "tag": tag, "context": 131072, "max_batch": 32, "tool": "ncu-tensor"})
        return out, J.loads((tmp_path / "runs" / "r1" / "profile" / tag / "kernels.json").read_text())

    out, kj = outcome([bad], "all-nan")
    assert "measured nothing" in out["error"] and "Allocation failed" in out["error"] and kj["kernels"] == []
    assert kj["missing"] == [bad["name"]] and "Allocation failed" in kj["tool_errors"][0]
    out, kj = outcome([good, bad], "some-nan")
    assert not out.get("error") and out["partial"]["measured"] == 1 and out["partial"]["missing"] == [bad["name"]]
    assert [k["name"] for k in kj["kernels"]] == ["k_good"] and not any(
        isinstance(v, float) and math.isnan(v) for k in kj["kernels"] for v in k.values())
    out, kj = outcome([good], "clean")
    assert not out.get("error") and "partial" not in out and kj["missing"] == []
