"""Stage v2's pieces of the kernel loop (docs/v2_deepseek.md): the first ranking from stage v1's records, ops that are
methods keeping their tensors on their object, the lead-only tracer, and the stage itself in the run spec.

    timeout 600 /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_kernel_v2.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from arc import kernel_groups, kernel_loop, kernel_tasks, kernel_v1
from arc.spec import RunSpec

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "infra" / "launcher"))

PROBE = {"source": "measured", "dram_gbs": 4000.0, "l2_gbs": 8000.0, "l2_bytes": 0, "launch_us": 2.0,
         "bf16_tflops": 800.0, "fp8_tflops": 1600.0}
GROUPS = {"groups": [{"name": "dense multiplies", "pattern": "_block32_gemm", "limit": "memory"},
                     {"name": "sparse attention kernels", "pattern": "^_k1_", "limit": "memory"},
                     {"name": "messages between GPUs (NCCL)", "pattern": "nccl", "limit": "network"},
                     {"name": "hyper-connections", "pattern": "_hc_", "limit": "none"}]}
NAMES = ["_block32_gemm_kernel", "_k1_main", "ncclDevKernel_AllReduce", "_hc_transition_b"]
US = [5000.0, 1500.0, 1300.0, 500.0]  # per step, 10 steps


def _recording() -> bytes:
    ks, t = [], 0
    for _ in range(10):
        for i, us in enumerate(US):
            ks.append([t, int(us * 1e3), i, 7])
            t += int(us * 1e3) + 1000
    return gzip.compress(json.dumps({"names": NAMES, "kernels": ks, "host_calls": {}}).encode())


def _folder(tmp: Path, sha: str | None = None) -> tuple[Path, bytes]:
    rec = _recording()
    d = tmp / "B-1"
    d.mkdir(parents=True)
    (d / "profile_groups.json").write_text(json.dumps(GROUPS))
    limits = [{"rows": [{"limit_row": "memory", "groups": ["dense multiplies", "sparse attention kernels"], "measured_ms": 6.5,
                         "limit_ms": 1.3, "lost_ms": 5.2, "basis": "v0.5 memory bound"},
                        {"limit_row": "network", "groups": ["messages between GPUs (NCCL)"], "measured_ms": 1.3,
                         "limit_ms": 0.03, "lost_ms": 1.27, "basis": "v0.5 network bound"},
                        {"limit_row": "none", "groups": ["hyper-connections"], "measured_ms": 0.5, "limit_ms": 0.0,
                         "lost_ms": 0.5, "basis": "zero"}]}]
    (d / "D1.json").write_text(json.dumps({
        "scenario": {"id": "D1", "kind": "decode", "batch": 1, "prompt_tokens": 512},
        "windows": [{"step_ms": [8.6, 8.5, 8.7], "recorded": {"ranks": [
            {"rank": 0, "file": "/results/profile/x/B-1/prof_0_rank0.json.gz", "steps": 10.0, "busy_ms": 8.3,
             "sha256": sha or hashlib.sha256(rec).hexdigest()}]}}],
        "limits": limits}))
    return d, rec


def test_v1_records_become_the_loops_first_measurement(tmp_path):
    d, rec = _folder(tmp_path)
    got = []

    def fetch(remote, local):
        got.append(remote)
        local.write_bytes(rec)
    res = kernel_v1.engine_result(d, tmp_path / "cache", fetch=fetch)
    r = res["step"]["regimes"][0]
    assert (r["batch"], r["context_tokens"], r["wall_ms"]) == (1, 512, 8.6)
    assert [k["name"] for k in r["kernels"]] == NAMES and r["kernels"][0]["us_per_step"] == pytest.approx(5000.0)
    b = res["v1"]["decode b1"]["bounds"]
    # the memory row's 1.3 ms shared by time: 5000 / 6500 of it to the GEMM
    assert b["_block32_gemm_kernel"]["floor_us"] == pytest.approx(1300 * 5000 / 6500, rel=1e-3)
    assert b["_hc_transition_b"]["floor_us"] == 0.0 and b["_hc_transition_b"]["family"] == "elementwise"
    assert (b["_block32_gemm_kernel"]["family"], b["_k1_main"]["family"], b["ncclDevKernel_AllReduce"]["family"]) == \
        ("gemm", "attention", "collective")
    kernel_v1.engine_result(d, tmp_path / "cache", fetch=fetch)
    assert len(got) == 1  # copied into the run once


def test_a_recording_that_is_not_the_records_one_is_refused(tmp_path):
    d, rec = _folder(tmp_path, sha="0" * 64)
    with pytest.raises(kernel_v1.V1Error, match="sha256"):
        kernel_v1.engine_result(d, tmp_path / "cache", fetch=lambda r, local: local.write_bytes(rec))


def test_the_v1_ranking_is_against_the_v05_bound_and_never_closes_a_gap(tmp_path):
    d, rec = _folder(tmp_path)
    res = kernel_v1.engine_result(d, tmp_path / "cache", fetch=lambda r, local: local.write_bytes(rec))
    p = kernel_loop.build_profile(res, None, PROBE)
    s = {x["site"]: x for x in p["sites"]}
    assert [x["site"] for x in p["sites"]][:2] == ["_block32_gemm_kernel", "ncclDevKernel_AllReduce"]
    assert s["_block32_gemm_kernel"]["floor_us"] == pytest.approx(0.8 * 1000.0, rel=1e-3)  # weight 0.8, one regime
    assert s["_block32_gemm_kernel"]["v1"]["decode b1"]["limit_row"] == "memory"
    assert s["_k1_main"]["family"] == "attention" and not s["_k1_main"]["traced"]


class _Orch:
    def __init__(self, recs):
        self.recs, self.dry = recs, True
        self.spec = RunSpec.model_validate({"model": "a/b"})

    def read(self, stream):
        return self.recs


def test_a_gain_is_never_judged_against_the_v1_records():
    recs = [{"kind": "profile", "commit": "c1", "id": "P0", "source": "v1"}]
    k = kernel_loop.KernelLoop(_Orch(recs))
    assert k.measured("c1") is None
    recs.append({"kind": "profile", "commit": "c1", "id": "P1", "source": "engine job"})
    assert k.measured("c1")["id"] == "P1"


def test_v1_records_from_another_checkout_count_when_the_engine_is_the_same(tmp_path):
    """Hermetic: a repository of its own, so the answer never depends on the checkout the suite runs in (a worktree, or
    the suite's one-commit archive). The app's own code and a settings file's notes are not the engine; its code is."""
    def git(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(files: dict[str, str]) -> str:
        for name, text in files.items():
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", "c")
        return git("rev-parse", "HEAD")
    git("init", "-q")
    settings = lambda note: json.dumps({"settings": {"frozen-1203": {"engine": {"chunk": 4096}}}, "notes": note})  # noqa: E731
    c1 = commit({"engine/x.py": "a = 1\n", "arc/orchestrator.py": "v = 1\n", "infra/launcher/deepseek_v41.json": settings("a")})
    c2 = commit({"arc/orchestrator.py": "v = 2\n", "infra/launcher/deepseek_v41.json": settings("b")})
    c3 = commit({"engine/x.py": "a = 2\n"})
    tree = kernel_loop.KernelLoop.engine_tree
    assert tree(c1, tmp_path) == tree(c2, tmp_path) != c1  # the app's code and the notes changed, not the engine
    assert tree(c3, tmp_path) != tree(c2, tmp_path)  # the engine's own code changed
    assert tree("not-a-commit", tmp_path) == "not-a-commit"


# ---- methods that keep their tensors on their object ----------------------------------------------------------------
class _Proj:
    def __init__(self, torch):
        self.weight = torch.arange(12.0).reshape(3, 4)
        self.scale = torch.tensor([2.0])

    def __call__(self, x, x_scale=None, config=None):
        return x @ self.weight.T * self.scale


def test_a_method_records_its_objects_tensors_after_its_own():
    torch = pytest.importorskip("torch")
    import kernel_trace
    p, x = _Proj(torch), torch.ones(2, 4)
    ins = kernel_trace.op_inputs((p, x), {"config": "c"}, ("weight", "scale"))
    assert [tuple(t.shape) for t in ins] == [(2, 4), (3, 4), (1,)]
    with pytest.raises(TypeError, match="no tensor"):
        kernel_trace.op_inputs((p, x), {}, ("bias",))


def test_the_binder_hands_a_kernel_the_objects_tensors():
    torch = pytest.importorskip("torch")
    import kernel_slots
    seen = []

    def kernel_fn(x, w, s):
        seen.append(tuple(t.shape for t in (x, w, s)))
        return x @ w.T * s
    p, x = _Proj(torch), torch.ones(2, 4)
    run = kernel_slots.method(kernel_fn, ("weight", "scale"))
    assert torch.equal(run(p, x, config="ignored"), p(x))
    assert seen == [((2, 4), (3, 4), (1,))]


def test_only_the_lead_rank_traces(tmp_path, monkeypatch):
    import kernel_slots
    (tmp_path / "arc_kernels").mkdir()
    (tmp_path / "arc_kernels" / "sites.json").write_text("[]")
    opened = []
    import kernel_trace
    monkeypatch.setattr(kernel_trace, "open_trace", lambda *a, **k: opened.append(a) or None)
    worker = {"decode_regime": lambda *a, **k: {}, "prefill_regime": lambda *a, **k: {}}
    cfg = {"kernels": str(tmp_path), "result": str(tmp_path / "r.json")}
    kernel_slots.hook(cfg, {}, dict(worker), lead=False)
    assert not opened
    kernel_slots.hook(cfg, {}, dict(worker), lead=True)
    assert len(opened) == 1


def test_a_site_map_may_name_an_objects_tensors():
    gaps = [{"site": "_block32_gemm_kernel", "lost_s_per_h": 100.0}]
    ok, why, sites = kernel_loop.KernelLoop.check_map(json.dumps([{
        "site": "dense", "ref": "pkg.mod:Gemm.__call__", "family": "gemm", "phase": "weights", "kernels": ["_block32"],
        "self": ["weight", "scale"]}]), gaps)
    assert ok and sites[0]["self"] == ["weight", "scale"]
    bad, why, _ = kernel_loop.KernelLoop.check_map(json.dumps([{
        "site": "dense", "ref": "pkg.mod:Gemm.__call__", "family": "gemm", "phase": "weights", "kernels": ["_block32"],
        "self": ["weight; import os"]}]), gaps)
    assert not bad


# ---- the stage --------------------------------------------------------------------------------------------------------
OFF = {k: False for k in ("kernels", "step", "sched", "runtime", "specdec", "arith", "quant")}


def test_stage_v2_is_the_kernel_loop_alone():
    s = RunSpec.model_validate({"model": "a/b", "stage": "v2", "kernel_loop": {"enabled": True}, "lanes": OFF})
    assert s.stage == "v2" and s.kernel_loop.step_prompt_tokens == 512
    with pytest.raises(ValueError, match="kernel_loop.enabled"):
        RunSpec.model_validate({"model": "a/b", "stage": "v2", "lanes": OFF})
    with pytest.raises(ValueError, match="lanes off"):
        RunSpec.model_validate({"model": "a/b", "stage": "v2", "kernel_loop": {"enabled": True}})
    with pytest.raises(ValueError, match="v0_loads"):
        RunSpec.model_validate({"model": "a/b", "v0_loads": [16]})


# ---- the stage through the real orchestrator, on the mock engine (no GPU, no Modal, no API) ----------------------------
from arc.tests.test_launcher_dry import _create, _stream, home  # noqa: E402,F401  (the fixture)
from arc.tests.test_kernel_loop_dry import ATT, GEMM, MOE, NONE, _run  # noqa: E402


def test_stage_v2_runs_only_the_kernel_loop_and_no_load(home):  # noqa: F811
    rid = _create(home, {"model": "openai/gpt-oss-20b", "budget_usd": 800, "timeline_h": 168, "dry_run": True, "stage": "v2",
                         "workload": {"conc": [1, 8]}, "lanes": OFF, "v0_loads": [16],
                         "kernel_loop": {"enabled": True, "budget_usd": 700, "min_lost_s_per_h": 2, "max_rounds": 2}})
    p = _run(home, rid, {MOE: [{"kind": "good", "cut": 0.4}, *NONE * 3], GEMM: NONE * 4})
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    ph = _stream(home, rid, "phases")
    done = [r["phase"] for r in ph if r["kind"] == "phase_done"]
    assert done == ["feasibility", "weights", "reference", "engine", "loop", "report"]
    assert {r["phase"] for r in ph if r["kind"] == "phase_skipped"} == {"plan", "hardware", "calibration", "profile", "accounting",
                                                                         "winner", "release"}
    assert not _stream(home, rid, "points")  # every engine job is a kernel test: no benchmark load, no diagnostic load
    bench = _stream(home, rid, "benchmark")
    v0 = [r for r in bench if r["kind"] == "v0_point"]
    assert [r["conc"] for r in v0] == [16] and v0[0]["point"]
    order = [r["tag"] for r in _stream(home, rid, "jobs") if r["kind"] == "job_done" and r["job"] == "resin"]
    assert order[:2] == ["v0-c16", "engine"]  # v0 first, in the engine phase, then the kernel test the loop starts from
    pair = [(r["role"], r["conc"]) for r in bench if r["kind"] == "fixedbench_point"]
    assert pair[:2] == [("stock", 16), ("kept", 16)]  # after the first kept kernel; again at the end for a newer head
    assert "Stages v0 and v2" in (home / "runs" / rid / "report.md").read_text()
    assert [r for r in _stream(home, rid, "jobs") if r["kind"] == "job_done" and r["job"] == "resin"]
    assert not [r for r in _stream(home, rid, "agents") if r["kind"] == "agent_start" and r.get("lane") not in
                ("kernels", "ksites", "ktask", "review", None)]
    assert [r for r in _stream(home, rid, "kloop") if r["kind"] == "round_start"]


def test_a_run_may_name_its_engine_setting():
    from infra.launcher import named_settings
    model = "deepseek-ai/DeepSeek-V4.1-Flash"
    d = named_settings.find(model, "H200", 4)
    topo = named_settings.topology(model, "H200", 4, {"attn_dp": 4, "cp": 1, "ep": 4}, "frozen-1203")
    assert (topo["attn_dp"], topo["cp"], topo["ep"]) == (1, 4, 4)
    assert named_settings.refusal(model, "H200", 4, 4, topo, "frozen-1203") is None
    assert "has not passed its gate" in named_settings.refusal(model, "H200", 4, 4, topo, "frozen-1203-a")
    assert "no setting" in named_settings.refusal(model, "H200", 4, 4, topo, "nope")
    got = named_settings.launch(model, "H200", 4, topo, name="frozen-1203")
    assert got["env"]["ARC_HOPPER_FP8_GEMM"] == "native" and d["default"] != "frozen-1203"
    assert RunSpec.model_validate({"model": model, "setting": "frozen-1203"}).setting == "frozen-1203"


def test_a_v2_engine_job_is_costed_without_the_benchmarks_loads():
    from arc.orchestrator import JOB_MIN, Orchestrator
    o = Orchestrator.__new__(Orchestrator)
    o.spec = RunSpec.model_validate({"model": "a/b", "stage": "v2", "kernel_loop": {"enabled": True}, "lanes": OFF,
                                     "workload": {"conc": [16, 1, 64], "duration_s": 3600},
                                     "reliability": {"start_extra_min": 45}})
    assert Orchestrator.job_minutes(o, "resin") == JOB_MIN["resin"] + 45  # the kernel loop's task cost, its gates
    assert Orchestrator.job_minutes(o, "reference") == JOB_MIN["reference"] + 45
    assert Orchestrator.job_minutes(o, "kar") == JOB_MIN["kar"]


def test_recorded_calls_come_from_the_recording_pass_never_from_warm_up_or_captured_graphs(tmp_path, monkeypatch):
    """Resin captures its largest graph first and warms up on dummy data, and a captured graph's buffers read after its
    replay can hold another call's data (run 1204-013634: another layer's page tables): none of them fills an op's
    recorded calls. They come from the recording pass, the op called eagerly with its real inputs."""
    torch = pytest.importorskip("torch")
    import kernel_trace
    (tmp_path / "toy_v2_ops.py").write_text("import torch\n\n\ndef gemm(x, w):\n    return x @ w\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import toy_v2_ops

    class G:
        def capture_begin(self):
            self.calls = []

        def capture_end(self):
            pass

        def replay(self):
            for x, w, y in self.calls:
                y.copy_(x @ w)
    t = kernel_trace.Tracer([{"site": "gemm", "ref": "toy_v2_ops:gemm", "family": "gemm", "phase": "p", "kernels": ["g"]}],
                            tmp_path / "g", graph_cls=G)
    t.install()
    w = torch.randn(8, 4)
    toy_v2_ops.gemm(torch.zeros(3, 8), w)  # warm-up on dummy data, outside any window: not recorded
    graphs = {}
    for rows in (64, 1):  # the largest first, as Resin captures
        g = graphs[rows] = G()
        g.capture_begin()
        for _ in range(3):
            x = torch.zeros(rows, 8)
            g.calls.append((x, w, toy_v2_ops.gemm(x, w)))
        g.capture_end()

    class Engine:
        def step(self):
            for x, _, _ in graphs[1].calls:
                x.copy_(torch.randn_like(x))
            graphs[1].replay()
    e = Engine()
    with t.window("decode b1", e):
        e.step()
    t.snapshot()
    assert not t._held and not t.golden["gemm"]  # the timed, graphed pass records nothing
    with t.window("decode b1", e):
        with t.recording("decode b1"):
            toy_v2_ops.gemm(torch.randn(1, 8), w)
    t.remove()
    z = np.load(tmp_path / "g" / t.result({"regimes": []})["sites"][0]["golden"].split("/")[-1])
    n = len({k.split('_')[0] for k in z.files})
    assert n == 1 and z["c0_x0"].shape[0] == 1 and np.allclose(z["c0_x0"] @ z["c0_x1"], z["c0_y"], atol=1e-5)


def test_graph_capture_holds_nothing_for_recording(tmp_path, monkeypatch):
    """Calls inside a graph capture are counted by their graphs' replays and never held for recording (the DeepSeek
    kernel-test job's tracing rank ran out of memory holding them; run 1204-013634's held calls read another layer's
    data after the replay)."""
    torch = pytest.importorskip("torch")
    import kernel_trace
    (tmp_path / "toy_v2_cap.py").write_text("import torch\n\n\ndef gemm(x, w):\n    return x @ w\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import toy_v2_cap

    class G:
        def capture_begin(self):
            pass

        def capture_end(self):
            pass

        def replay(self):
            pass
    t = kernel_trace.Tracer([{"site": "gemm", "ref": "toy_v2_cap:gemm", "family": "gemm", "phase": "p", "kernels": ["g"]}],
                            tmp_path / "g", graph_cls=G)
    t.install()
    w = torch.randn(8, 4)
    graphs = []
    for rows in (256, 16, 8, 4, 2):
        g = G()
        graphs.append(g)
        g.capture_begin()
        for _ in range(3):
            toy_v2_cap.gemm(torch.zeros(rows, 8), w)
        g.capture_end()
    t.remove()
    assert t._held == [] and t.held_bytes == 0 and sum(len(v) for v in t.captured.values()) == 5


def test_fp8_weights_are_recorded_as_their_bytes_and_read_back_exactly(tmp_path):
    torch = pytest.importorskip("torch")
    import kernel_trace
    from arc import kernel_tasks
    w = (torch.randn(64, 32) * 3).to(torch.float8_e4m3fn)
    raw = kernel_trace.stored(w).numpy()
    assert raw.dtype == np.uint8 and raw.nbytes == w.numel()  # a quarter of a float32 copy
    ns: dict = {}
    exec(kernel_tasks.INPUTS.split("HERE = ")[0] + "DT = {'float8_e4m3fn': torch.float8_e4m3fn, 'bf16': torch.bfloat16}\n"
         + "def as_dtype" + kernel_tasks.INPUTS.split("def as_dtype")[1].split("def recorded")[0], ns)
    back = ns["as_dtype"](torch.from_numpy(raw), "float8_e4m3fn")
    assert back.dtype == torch.float8_e4m3fn and torch.equal(back.view(torch.uint8), w.view(torch.uint8))
    assert ns["as_dtype"](torch.ones(2), "bf16").dtype == torch.bfloat16


def test_a_job_stopped_in_its_lease_wait_is_never_waited_for_again(tmp_path, monkeypatch):
    """A stop while a job waits for its GPU lease launches nothing; a resumed orchestrator must not wait for a person to
    confirm that it ended (deepseek-v4-1-flash-h200x4-1203-143750, 14:49)."""
    from arc import orchestrator as om
    o = om.Orchestrator.__new__(om.Orchestrator)
    o.rid, o.dir, o.dry = "r1", tmp_path, False
    recs = {"jobs": [{"kind": "job_start", "job": "reference", "tag": "reference", "gpu": True, "app": "arc-run-r1-reference"}],
            "control": [{"kind": "run_stopped", "summary": "run-r1-reference: stopped while waiting for a GPU lease"}]}
    o.read = lambda s: recs.get(s, [])
    o.rec = lambda s, k, **kw: recs.setdefault(s, []).append({"kind": k, **kw})
    waited = []
    o._confirm_ended = lambda *a, **k: waited.append(a)
    o.look_for_jobs()
    assert not waited and recs["jobs"][-1]["kind"] == "job_done" and recs["jobs"][-1]["never_started"]
    recs["control"] = []  # without the run's own record of the stop, the job is confirmed as before
    recs["jobs"] = recs["jobs"][:1]
    o.look_for_jobs()
    assert len(waited) == 1


# ---- an op whose weights are too large to travel with its recorded calls (a MoE layer's experts) -----------------------
STORE_REF = ("import torch\n\n\ndef reference(x, w, s):\n    return (x.float() @ (w.float() * s.float()).T).to(torch.bfloat16)\n\n\n"
             "def from_numpy(a, device):\n    return [torch.from_numpy(a[0]).to(device).to(torch.bfloat16), "
             "torch.from_numpy(a[1]).to(device), torch.from_numpy(a[2]).to(device)]\n")


def test_large_weights_are_recorded_by_content_and_the_check_reads_them_from_the_store(tmp_path, monkeypatch):
    """A planted site: an object op with a weight above the store threshold. Its recorded calls keep only the activations
    and a reference; the weight is saved once by content; the correctness check reads it from the store, refuses a
    store whose bytes are not the recorded sha256, and a wrong reference still fails."""
    torch = pytest.importorskip("torch")
    import kernel_trace
    from arc import kernel_check, kernel_tasks
    monkeypatch.setattr(kernel_trace, "STORE_MIN", 1 << 12)
    (tmp_path / "toy_big_ops.py").write_text(
        "import torch\n\n\nclass Experts:\n    def __init__(self, w, s):\n        self.w, self.s = w, s\n\n"
        "    def __call__(self, x):\n        return (x.float() @ (self.w.float() * self.s.float()).T).to(torch.bfloat16)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import toy_big_ops
    t = kernel_trace.Tracer([{"site": "experts", "ref": "toy_big_ops:Experts.__call__", "family": "moe", "phase": "p",
                              "kernels": ["e"], "self": ["w", "s"]}], tmp_path / "trace", graph_cls=type(
        "G", (), {"capture_begin": None, "capture_end": None, "replay": None}))
    t.install()
    ops = [toy_big_ops.Experts(torch.randn(64, 32), torch.rand(1) + 0.5) for _ in range(2)]
    with t.window("decode b1"), t.recording("decode b1"):
        for op in ops + ops:  # four calls: two objects (two weights), each called twice
            op(torch.randn(3, 32).bfloat16())
    t.snapshot()
    t.remove()
    g = tmp_path / "trace" / t.result({"regimes": []})["sites"][0]["golden"].split("/")[-1]
    z = np.load(g)
    assert {"c0_x0", "c0_x1@ref", "c0_x2", "c0_y"} <= set(z.files) and "c0_x1" not in z.files  # the weight by content
    store = tmp_path / "trace" / "store"
    assert len(list(store.glob("*.npy"))) == 2  # each weight once, however often it was recorded
    assert kernel_loop.by_content(g)
    site = {"site": "experts", "family": "moe", "regimes": {"decode b1": {"us": 5.0, "calls": 1, "shapes": [
        {"count": 1, "tensors": [{"name": "x0", "role": "in", "shape": [3, 32], "dtype": "bf16", "std": 1.0},
                                 {"name": "x1", "role": "in", "shape": [64, 32], "dtype": "float32", "std": 1.0},
                                 {"name": "x2", "role": "in", "shape": [1], "dtype": "float32", "std": 0.3, "mean": 1.0},
                                 {"name": "y", "role": "out", "shape": [3, 64], "dtype": "bf16"}]}]}}}
    d = tmp_path / "task"
    d.mkdir()
    for k, v in kernel_tasks.write(site, task="t", attempt_no=0, base_commit="", profile="P", probe=PROBE, baseline="",
                                   base_kernel="", reference=STORE_REF, arch="sm_90", measured={}).items():
        (d / k).write_text(v) if isinstance(v, str) else (d / k).write_bytes(v)

    def check(ref: str, *extra) -> dict:
        (d / "reference.py").write_text(ref)
        (d / "k.py").write_text(ref + "\nkernel_fn = reference\n")
        subprocess.run([sys.executable, kernel_check.__file__, "--task", str(d), "--kernel", str(d / "k.py"), "--out",
                        str(d / "r.json"), "--golden", str(g), "--trusted-kernel", *extra], check=True, capture_output=True,
                       timeout=300)
        return json.loads((d / "r.json").read_text())
    r = check(STORE_REF, "--store", str(store))
    assert r["golden"]["ok"] and r["golden"]["checked"] == 3, r.get("why")
    assert not check(STORE_REF.replace("x.float() @", "1.05 * x.float() @"), "--store", str(store))["golden"]["ok"]
    assert "no --store" in check(STORE_REF)["why"]
    f = next(store.glob("*.npy"))
    a = np.load(f)
    a.flat[0] += 1
    np.save(f, a)
    assert "sha256" in check(STORE_REF, "--store", str(store))["why"]


# ---- a kernel that keeps an op's weights in a layout of its own -----------------------------------------------------------
PREP_SITE = {"site": "proj", "family": "gemm", "self": ["w"], "regimes": {"decode b1": {"us": 5.0, "calls": 1, "shapes": [
    {"count": 1, "tensors": [{"name": "x0", "role": "in", "shape": [4, 32], "dtype": "float32", "std": 1.0},
                             {"name": "x1", "role": "in", "shape": [16, 32], "dtype": "float32", "std": 1.0},
                             {"name": "y", "role": "out", "shape": [4, 16], "dtype": "float32"}]}]}}}
PREP_REF = "import torch\n\n\ndef reference(x, w):\n    return x @ w.T\n"
PREPARED = ("import torch\n\n\ndef prepare(w):\n    return (w.T.contiguous() * 2,)\n\n\n"  # its own layout: transposed, doubled
            "def kernel_fn(x, wt2):\n    return (x @ wt2) / 2\n")


def _prep_task(tmp_path, recorded=None):
    from arc import kernel_tasks
    d = tmp_path / "task"
    d.mkdir()
    files = kernel_tasks.write(PREP_SITE, task="t", attempt_no=0, base_commit="", profile="P", probe=PROBE,
                               baseline="from reference import reference as kernel_fn\n", base_kernel="", reference=PREP_REF,
                               arch="sm_90", measured={}, recorded=recorded)
    for k, v in files.items():
        (d / k).write_text(v) if isinstance(v, str) else (d / k).write_bytes(v)
    return d, files


def test_a_kernel_with_its_own_weight_layout_is_checked_through_prepare(tmp_path):
    pytest.importorskip("torch")
    from arc import kernel_check
    d, files = _prep_task(tmp_path)
    assert 'entry = "arc_entry"' in files["task.toml"] and json.loads(files["spec.json"])["own"] == 1
    assert "def arc_entry" in files["baseline.py"] and "prepare(*those tensors)" in files["DESCRIPTION.md"]

    def check(src: str) -> dict:
        (d / "k.py").write_text(src)
        subprocess.run([sys.executable, kernel_check.__file__, "--task", str(d), "--kernel", str(d / "k.py"), "--out",
                        str(d / "r.json")], check=True, capture_output=True, timeout=300)
        return json.loads((d / "r.json").read_text())
    r = check(PREPARED)
    assert r["pass"], r["why"]
    assert all(p["rejected"] for p in r["plants"].values())
    assert not check(PREPARED.replace("w.T.contiguous() * 2", "w.T.contiguous()"))["pass"]  # a wrong conversion fails
    assert not check(PREPARED.replace("def prepare", "def unused"))["pass"]  # without prepare it gets the engine's layout


def test_the_tasks_own_entry_converts_once_and_again_when_the_weights_change(tmp_path):
    torch = pytest.importorskip("torch")
    _, files = _prep_task(tmp_path)
    calls = []
    src = PREPARED.replace("def prepare(w):\n", "def prepare(w):\n    CALLS.append(1)\n") + kernel_tasks_footer(files)
    g = {"CALLS": calls}
    exec(src, g)
    x, w = torch.randn(4, 32), torch.randn(16, 32)
    for _ in range(3):
        assert torch.allclose(g["arc_entry"](x, w), x @ w.T, atol=1e-5)
    assert len(calls) == 1  # a benchmark times the kernel, not the conversion
    w.copy_(torch.randn(16, 32))  # new weights in the same buffer
    assert torch.allclose(g["arc_entry"](x, w), x @ w.T, atol=1e-5) and len(calls) == 2


def kernel_tasks_footer(files: dict) -> str:
    return files["baseline.py"].split("\n", 1)[1]  # the baseline's footer, without its first (import) line


def test_the_binder_converts_an_objects_weights_once_when_it_is_built(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import hashlib as h

    import kernel_slots
    (tmp_path / "toy_prep_ops.py").write_text("class Proj:\n    def __init__(self, w):\n        self.w = w\n\n"
                                              "    def __call__(self, x):\n        return x @ self.w.T\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import toy_prep_ops
    d = tmp_path / "arc_kernels" / "proj"
    d.mkdir(parents=True)
    (d / "kernel.py").write_text(PREPARED)
    (d / "slot.json").write_text(json.dumps({"ref": "toy_prep_ops:Proj.__call__", "entry": "kernel_fn", "self": ["w"],
                                             "kernel_sha256": h.sha256(PREPARED.encode()).hexdigest()}))
    init, call = toy_prep_ops.Proj.__init__, toy_prep_ops.Proj.__call__
    try:
        assert kernel_slots.bind(tmp_path) == ["proj"]
        w, x = torch.randn(16, 32), torch.randn(4, 32)
        p = toy_prep_ops.Proj(w)
        assert p.w.shape == (32, 16) and torch.allclose(p.w, w.T * 2)  # converted at construction, before any call
        assert torch.allclose(p(x), x @ w.T, atol=1e-5) and p.w.shape == (32, 16)  # and not again
        assert "proj" in kernel_slots.called()
    finally:
        toy_prep_ops.Proj.__init__, toy_prep_ops.Proj.__call__ = init, call


def test_only_recorded_calls_are_scored(tmp_path):
    import io
    rec = io.BytesIO()
    np.savez(rec, c0_x0=np.zeros((4, 32), np.float32), **{"c0_x1@ref": np.frombuffer(json.dumps(
        {"sha256": "0" * 64, "shape": [16, 32], "dtype": "float32", "bytes": 2048}).encode(), np.uint8)}, c0_y=np.zeros((4, 16)))
    site = json.loads(json.dumps(PREP_SITE))
    site["regimes"]["decode b1"]["shapes"].append(json.loads(json.dumps(site["regimes"]["decode b1"]["shapes"][0])))
    site["regimes"]["decode b1"]["shapes"][1]["tensors"][0]["shape"] = [64, 32]  # a second form, never recorded
    from arc import kernel_tasks
    files = kernel_tasks.write(site, task="t", attempt_no=0, base_commit="", profile="P", probe=PROBE, baseline="",
                               base_kernel="", reference=PREP_REF, arch="sm_90", measured={}, recorded=rec.getvalue())
    ns: dict = {}
    exec(files["shapes.py"], ns)
    assert len(ns["SCORED"]) == 1 and any(n["name"].startswith("unrecorded_") for n in ns["NEARBY"])
    assert "checked for correctness, not scored" in files["DESCRIPTION.md"]


def test_kars_gpu_jobs_mount_the_store_when_the_task_needs_it(tmp_path):
    from arc.kar_spool import install, orchestrate, spool
    assert install.parse_spec("arc-spool:H200", ["store=1"])["store"] is True
    spool.validate({"name": "a", "image": "cuda-torch", "inputs": ["a"], "workdir": "a", "command": ["python", "x.py"],
                    "outputs": [], "gpu": {"type": "H200", "count": 1}, "max_seconds": 600, "max_usd": 1.0, "store": True},
                   _inputs(tmp_path))
    t = tmp_path / "task"
    t.mkdir()
    assert not orchestrate.by_content(t)
    np.savez(t / "recorded.npz", **{"c0_x1@ref": np.zeros(3, np.uint8)})
    assert orchestrate.by_content(t)


def _inputs(tmp_path):
    (tmp_path / "in" / "a").mkdir(parents=True)
    (tmp_path / "in" / "a" / "x.py").write_text("print(1)\n")
    return tmp_path / "in"


def test_prompt_reading_windows_rank_at_each_depth(tmp_path):
    """Stage v1 records of prompt reading (P*.json, one-step windows at several depths) become one regime per depth, and
    together they take the prompt-reading share of the weight."""
    d, rec = _folder(tmp_path)
    sha = hashlib.sha256(rec).hexdigest()
    win = lambda k, i: {"what": "prefill step", "step_index": i, "k": k, "step_ms": [300.0 + i],  # noqa: E731
                        "recorded": {"ranks": [{"rank": 0, "file": f"/results/profile/x/B-1/prof_{k}_rank0.json.gz",
                                                "steps": 10.0, "sha256": sha}]}}
    (d / "P2.json").write_text(json.dumps({"scenario": {"id": "P2", "kind": "prefill", "batch": 1, "prompt_tokens": 100000,
                                                        "chunk": 8192}, "windows": [win(1, 2), win(2, 6)], "limits": []}))
    res = kernel_v1.engine_result(d, tmp_path / "cache", fetch=lambda r, local: local.write_bytes(rec))
    names = [p["name"] for p in res["step"]["prefills"]]
    assert names == ["prefill 8192 tok @16k", "prefill 8192 tok @49k"]
    p = kernel_loop.build_profile(res, None, PROBE)
    w = {k: v["weight"] for k, v in p["regimes"].items()}
    assert w["prefill 8192 tok @16k"] == pytest.approx(0.1) and w["decode b1"] == pytest.approx(0.8)
    s = {x["site"]: x for x in p["sites"]}
    assert set(s["_block32_gemm_kernel"]["regimes"]) == {"decode b1", "prefill 8192 tok @16k", "prefill 8192 tok @49k"}


def test_the_reference_serves_deepseek_with_its_recipes_own_arguments():
    """The app's reference phase on DeepSeek (never run before 2026-12-03): vLLM serves it only with its tokenizer mode,
    the language-only model and the Engram tables in host memory, as the InferenceX recipe and the hand-run reference
    that measured 1,275 of 1,319 did; never with the recipe's drafter in the oracle."""
    from arc import fixed_benchmark as fb
    got = fb.oracle_server("deepseek-ai/DeepSeek-V4.1-Flash")
    args = got["serve_extra"]
    assert args[args.index("--tokenizer-mode") + 1] == "deepseek_v41" and "--language-model-only" in args
    assert json.loads(args[args.index("--engram-config") + 1]) == {"cpu_offload": True}
    assert "--speculative-config" not in args and "--max-num-seqs" not in args
    assert fb.oracle_server("openai/gpt-oss-20b") == {}
    src = (ROOT / "infra" / "launcher" / "job.py").read_text()
    assert "fixed_benchmark.oracle_server(spec.model)" in src and "**own)" in src


def test_spend_reads_the_lease_log_under_its_lock(tmp_path, monkeypatch):
    """A lease line half-written by another process must never be read (an orchestrator's spend check crashed on one,
    2026-12-03 15:53:42, kar smoke 3): the reader takes the lease log's shared lock, as arc.gpu_lease does."""
    import fcntl
    import threading

    from arc import spend
    log = tmp_path / "gpu_leases.jsonl"
    log.write_text(json.dumps({"op": "acquire", "id": "a", "gpus": 1, "label": "run-x-1", "pid": 1, "t": "2026-12-03T15:00:00-0800"}) + "\n")
    monkeypatch.setattr(spend, "LEASE_LOG", log)
    fh = open(log, "a")
    fcntl.flock(fh, fcntl.LOCK_EX)
    fh.write('{"op": "release", "id": "a", "t": "2026')  # a writer holding the lock, mid-line
    fh.flush()
    got = []
    t = threading.Thread(target=lambda: got.append(spend.lease_rows("run-x-")))
    t.start()
    t.join(0.5)
    assert t.is_alive() and not got  # the reader waits for the writer
    fh.write('-12-03T15:01:00-0800"}\n')
    fh.flush()
    fcntl.flock(fh, fcntl.LOCK_UN)
    fh.close()
    t.join(5)
    assert got and got[0][0]["end"] is not None


def test_a_lease_line_cut_short_by_a_full_disk_stops_no_reader(tmp_path, monkeypatch):
    """2026-12-03 15:52: the disk filled and the shared lease log ended in '{"op": "acquire", "id": "ba1cb' with no
    newline; every reader raised, so no agent could take a GPU. Such a line is a write that never completed."""
    from arc import gpu_lease
    good = json.dumps({"op": "release", "id": "a", "t": "x"})
    assert gpu_lease.parse(good + "\n" + '{"op": "acquire", "id": "ba1cb') == [json.loads(good)]
    assert gpu_lease.parse('{"op": "acq\n' + good + "\n") == [json.loads(good)]
    log = tmp_path / "gpu_leases.jsonl"  # the next writer starts a line of its own after the cut one
    log.write_text(good + "\n" + '{"op": "acquire", "id": "ba1cb')
    monkeypatch.setattr(gpu_lease, "LOG", log)
    gpu_lease.release("b")
    assert [r["id"] for r in gpu_lease.parse(log.read_text())] == ["a", "b"] and log.read_text().endswith("\n")


# ---- the engine's own implementation is where the search starts ------------------------------------------------------


def test_the_first_task_starts_from_the_engines_own_kernel(home):  # noqa: F811
    """A task author may write the engine's current implementation as seed.py; when it passes the loop's own check it is
    the first task's baseline (the spec: existing kernels are starting points), and a wrong one is refused."""
    rid = _create(home, {"model": "openai/gpt-oss-20b", "budget_usd": 800, "timeline_h": 168, "dry_run": True, "stage": "v2",
                         "workload": {"conc": [1, 8]}, "lanes": OFF,
                         "kernel_loop": {"enabled": True, "budget_usd": 700, "min_lost_s_per_h": 2, "max_rounds": 1}})
    p = _run(home, rid, {MOE: [{"kind": "good", "cut": 0.4}], ATT: [{"kind": "good", "cut": 0.4}],
                         "seeds": {MOE: "good", ATT: "wrong"}})
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    seeds = {r["site"]: r for r in _stream(home, rid, "kloop") if r["kind"] == "seed"}
    assert seeds[MOE]["passed"] and not seeds[ATT]["passed"], seeds
    tasks = {r["site"]: r for r in _stream(home, rid, "kloop") if r["kind"] == "task"}
    import subprocess as sp
    base = sp.run(["git", "show", f"{tasks[MOE]['commit']}:{tasks[MOE]['rel']}/baseline.py"], cwd=home, capture_output=True,
                  text=True).stdout
    assert "kernel_fn = reference" in base and "from reference import" not in base  # the seed, not the reference
    att = sp.run(["git", "show", f"{tasks[ATT]['commit']}:{tasks[ATT]['rel']}/baseline.py"], cwd=home, capture_output=True,
                 text=True).stdout
    assert "from reference import reference as kernel_fn" in att


# ---- prompt reading ranks next to decoding, weighted by the traffic ------------------------------------------------------
SHALLOW = {"name": "prefill 4096 tok", "tokens": 4096, "depth": 0, "wall_ms": 200.0}
DEEP = {"name": "prefill 4096 tok @122k", "tokens": 4096, "depth": 122880, "wall_ms": 600.0}


def test_the_traffic_split_comes_from_the_measured_point_and_chunks():
    pt = {"tput_per_gpu": 18000.0, "output_tput_per_gpu": 100.0, "cache_hit_rate": 0.95}
    got = kernel_loop.KernelLoop.share_from(pt, 16, [DEEP, SHALLOW], 4)
    # (18,000 - 100) x 4 x 0.05 = 3,580 prompt tokens/s read; a token costs the two chunks' mean, (0.2 + 0.6) / 2 / 4,096 s
    assert got["uncached_tok_s"] == pytest.approx(3580.0)
    assert got["prefill_share"] == pytest.approx(3580 * 0.4 / 4096, abs=1e-4)
    assert got["prefill_split"] == {"prefill 4096 tok": 0.25, "prefill 4096 tok @122k": 0.75}  # by their times
    assert got["shares"] == {"16": got["prefill_share"]} and [c["depth"] for c in got["chunks"]] == [0, 122880]
    one = kernel_loop.KernelLoop.share_from(pt, 16, [DEEP], 4)
    assert one["prefill_share"] == pytest.approx(3580 * 0.6 / 4096, abs=1e-4)
    none = kernel_loop.KernelLoop.share_from({**pt, "cache_hit_rate": None}, 16, [DEEP], 4)
    assert none["prefill_share"] is None and "cache_hit_rate" in none["why"]
    assert "prompt chunk" in kernel_loop.KernelLoop.share_from(pt, 16, [], 4)["why"]


def _res(trace: bool) -> dict:
    res = {"step": {"regimes": [{"batch": 1, "context_tokens": 512, "wall_ms": 14.0,
                                 "kernels": [{"name": "_block32_gemm_kernel", "us_per_step": 5000.0},
                                             {"name": "_hc_add_kernel", "us_per_step": 900.0}]}],
                    "prefill": {"tokens": 4096, "wall_ms": 200.0,
                                "kernels": [{"name": "_block32_gemm_kernel", "us_per_step": 60000.0},
                                            {"name": "_k1_main", "us_per_step": 20000.0}]},
                    "prefills": [{"prefill": True, "tokens": 4096, "depth": 122880, "name": "prefill 4096 tok @122k",
                                  "wall_ms": 600.0, "kernels": [{"name": "_block32_gemm_kernel", "us_per_step": 60000.0},
                                                                {"name": "_k1_main", "us_per_step": 250000.0},
                                                                {"name": "other", "us_per_step": 9000.0}]}]}}
    if trace:
        x = {"name": "c0", "count": 262, "tensors": [{"name": "x0", "role": "in", "shape": [4096, 5120], "dtype": "bf16"},
                                                     {"name": "x1", "role": "in", "shape": [4608, 5120], "dtype": "float8_e4m3fn"},
                                                     {"name": "y", "role": "out", "shape": [4096, 4608], "dtype": "bf16"}]}
        d = {"name": "c0", "count": 262, "tensors": [{**x["tensors"][0], "shape": [1, 5120]}, x["tensors"][1],
                                                     {**x["tensors"][2], "shape": [1, 4608]}]}
        res["trace"] = {"sites": [{"site": "dense", "ref": "eng.k3:Fp8Block32Gemm.__call__", "family": "gemm",
                                   "regimes": {"decode b1": {"us": 5000.0, "counted": ["_block32_gemm_kernel"], "calls": 262, "shapes": [d]},
                                               "prefill 4096 tok": {"us": 60000.0, "counted": ["_block32_gemm_kernel"], "calls": 262, "shapes": [x]},
                                               "prefill 4096 tok @122k": {"us": 60000.0, "counted": ["_block32_gemm_kernel"],
                                                                          "calls": 262, "shapes": [x]}}}]}
    return res


def test_a_prompt_chunk_at_depth_is_a_regime_of_its_own():
    wr = {"shares": {16: 0.35}, "prefill_share": 0.35,
          "prefill_split": {"prefill 4096 tok": 0.25, "prefill 4096 tok @122k": 0.75}}
    p = kernel_loop.build_profile(_res(False), wr, PROBE)
    w = {k: v["weight"] for k, v in p["regimes"].items()}
    assert w == pytest.approx({"decode b1": 0.65, "prefill 4096 tok": 0.0875, "prefill 4096 tok @122k": 0.2625})
    s = {x["site"]: x for x in p["sites"]}
    assert set(s["_k1_main"]["regimes"]) == {"prefill 4096 tok", "prefill 4096 tok @122k"}  # the shallow chunk too
    assert "other" not in s  # the profiler table's tail is not a kernel
    # seconds per hour = weight x 3,600 x (us - floor) / the regime's wall (no floor without shapes or v1 bounds)
    assert s["_k1_main"]["lost_s_per_h"] == pytest.approx(0.0875 * 3600 * 20 / 200 + 0.2625 * 3600 * 250 / 600)
    assert s["_block32_gemm_kernel"]["lost_s_per_h"] == pytest.approx(0.65 * 3600 * 5 / 14 + 2 * 0.0875 * 3600 * 60 / 200)
    even = kernel_loop.build_profile(_res(False), {"shares": {16: 0.35}, "prefill_share": 0.35}, PROBE)
    assert even["regimes"]["prefill 4096 tok"]["weight"] == pytest.approx(0.175)  # no split measured: equal parts


def test_kernels_no_site_counts_are_ranked_and_a_new_site_map_is_asked_for():
    """With a trace, a prompt chunk's kernels that no site of the map counts are ranked as sites of their own (not
    tasked), and the loop asks for a site map of them when one would be picked; a kernel the map was asked about is not
    asked about again. Elementwise kernels stay with the fusion levers."""
    wr = {"shares": {16: 0.35}, "prefill_share": 0.35,
          "prefill_split": {"prefill 4096 tok": 0.25, "prefill 4096 tok @122k": 0.75}}
    p = kernel_loop.build_profile(_res(True), wr, PROBE)
    s = {x["site"]: x for x in p["sites"]}
    assert set(s) == {"dense", "_k1_main"} and s["_k1_main"]["unmapped"] and not s["_k1_main"]["traced"]
    assert s["_k1_main"]["family"] == "unknown"  # its name says nothing; the site map names its op and family
    # the projections in a prompt chunk are bound by math: 2 x 4,096 x 4,608 x 5,120 flops on the FP8 pipe
    flops = 2 * 4096 * 4608 * 5120
    assert s["dense"]["floors"]["prefill 4096 tok"] == pytest.approx(262 * (flops / (1600 * 1e6) + 2.0), rel=1e-6)
    assert s["dense"]["floors"]["decode b1"] < 262 * 10  # decode stays bound by the weights' bytes
    recs = [{"kind": "profile", "id": "P0", "sites": [{"site": "_block32_gemm_kernel", "traced": False}]},
            {"kind": "site_map", "ok": True}]
    k = kernel_loop.KernelLoop(_Orch(recs))
    prof = {**p, "id": "P1", "floor_probed": True}
    gaps = kernel_loop.kernel_groups.arms([{**x, "why_not": None if x.get("traced", True) else "no traced shapes"}
                                           for x in prof["sites"]], [], [])
    assert k.offered() == {"_block32_gemm_kernel"}  # an old record: the untraced kernels of the profile before it
    assert [x["site"] for x in k.unmapped(gaps)] == ["_k1_main"]
    recs.append({"kind": "site_map", "ok": False, "offered": ["_k1_main"]})
    assert [x["site"] for x in k.unmapped(gaps)] == ["_k1_main"]  # a refused map is tried again (max_attempts)
    recs.append({"kind": "site_map", "ok": True, "offered": ["_k1_main"]})
    assert k.unmapped(gaps) == []
    recs.pop()
    assert k.cfg.max_open == 2
    open_ = [{"site": "a", "lost_s_per_h": 300.0, "why_not": None}, {"site": "b", "lost_s_per_h": 200.0, "why_not": None}]
    new = {"site": "k1p", "traced": False, "why_not": "no traced shapes"}
    assert k.unmapped(open_ + [{**new, "lost_s_per_h": 150.0}]) == []  # below the round's second pick: not worth a map
    assert [x["site"] for x in k.unmapped(open_ + [{**new, "lost_s_per_h": 250.0}])] == ["k1p"]
    have = [{"site": "dense", "ref": "a:b"}, {"site": "att", "ref": "c:d"}]
    assert kernel_loop.KernelLoop.merge_maps(have, [{"site": "att", "ref": "e:f"}, {"site": "k1p", "ref": "g:h"}]) == [
        {"site": "dense", "ref": "a:b"}, {"site": "att", "ref": "e:f"}, {"site": "k1p", "ref": "g:h"}]


class _CacheEngine:
    """A toy engine with a prefix cache: a request restores the longest cached prefix of 256-token blocks (`holds`: whether
    a finished request's prompt stays cached), then reads the rest in 4,096-token steps."""
    def __init__(self, holds: bool = True):
        self.holds, self.cache, self.queue, self.steps = holds, [], [], 0

    def clear_prefix_cache(self):
        self.cache = []

    def submit(self, ids, sampling_params=None):
        best = max((n for c in self.cache for n in [min(len(c), len(ids))] if c[:n] == ids[:n]), default=0)
        lease = type("Lease", (), {"cached_tokens": best // 256 * 256, "take_result": lambda self: [1]})()
        self.queue.append((ids, len(ids) - lease.cached_tokens))
        return lease

    def has_work(self):
        return bool(self.queue)

    def step(self):
        self.steps += 1
        ids, left = self.queue[0]
        if left > 4096:
            self.queue[0] = (ids, left - 4096)
            return []
        self.queue.pop(0)
        if self.holds:
            self.cache.append(list(ids))
        return [1]


def test_a_prompt_chunk_at_depth_reads_only_its_chunk(monkeypatch):
    torch = pytest.importorskip("torch")
    import resin_worker
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    need = 8192 + (resin_worker.PREFILL_TIMED + 2) * 4096
    pool = resin_worker.text_pool([list(range(100, 400)), list(range(500, 900))], need)
    assert len(pool) == need and pool[300:302] == [500, 501]  # the prompts one after another
    sp = lambda **kw: kw  # noqa: E731
    e = _CacheEngine()
    resin_worker.read_history(e, sp, pool, 8192)
    got = resin_worker.prefill_at_depth(e, sp, pool, 8192, 4096, profile=False)
    assert got["name"] == "prefill 4096 tok @8k" and got["computed_tokens"] == 4096 and "error" not in got
    assert len(got["wall_ms_each"]) == resin_worker.PREFILL_TIMED and got["wall_ms"] in got["wall_ms_each"]  # the median
    cold = _CacheEngine(holds=False)  # the history is not kept: every request reads all 12,288 tokens again
    resin_worker.read_history(cold, sp, pool, 8192)
    bad = resin_worker.prefill_at_depth(cold, sp, pool, 8192, 4096, profile=False)
    assert bad["computed_tokens"] > 4096 + 256 and "did not hold" in bad["error"]
    with pytest.raises(ValueError):
        resin_worker.prefill_at_depth(e, sp, pool[:9000], 8192, 4096, profile=False)


# ---- the served traffic's own shapes and time (the fixed benchmark's traffic shares) -----------------------------------
TRAFFIC = {"shares": {"decode/1/80000": 0.1, "decode/6/170000": 0.4, "mixed/6/200000": 0.4, "prefill/1/30000": 0.1},
           "evidence": {"decode/1/80000": {"bucket": ["decode", 1, 128000], "mean_step_ms": 14.0},
                        "decode/6/170000": {"bucket": ["decode", 8, 10**9], "mean_step_ms": 27.0},
                        "mixed/6/200000": {"bucket": ["mixed", 8, 10**9], "mean_step_ms": 75.0},
                        "prefill/1/30000": {"bucket": ["prefill", 1, 32000], "mean_step_ms": None}},
           "idle_share": 0.02}


def test_the_traffic_cells_split_mixed_steps_by_their_measured_decode_step():
    cells = kernel_loop.accounting_cells(TRAFFIC)
    # the mixed key: 27 ms of its 75 ms step is the decode step at the same users (decode part), the rest prompt reading
    mixed = [c for c in cells if c.get("from") == "mixed/6/200000"]
    assert [(c["kind"], c["tokens"]) for c in mixed] == [("decode", 170000), ("prompt", 200000)]
    assert mixed[0]["share"] == pytest.approx(0.4 * 27 / 75) and mixed[1]["share"] == pytest.approx(0.4 * 48 / 75)
    assert sum(c["share"] for c in cells) == pytest.approx(1.0)
    regs = {k: {} for k in ("decode b1 @80k", "decode b6 @170k", "prefill 4096 tok", "prefill 4096 tok @180k")}
    w = kernel_loop.cell_weights(regs, cells)
    assert w["decode b6 @170k"] == pytest.approx(0.4 + 0.4 * 27 / 75) and w["decode b1 @80k"] == pytest.approx(0.1)
    assert w["prefill 4096 tok @180k"] == pytest.approx(0.4 * 48 / 75)  # a 200k prompt read at depth
    assert w["prefill 4096 tok"] == pytest.approx(0.1)  # a 30k prompt is nearer the shallow chunk than 180k
    tie = kernel_loop.cell_weights({"decode b1": {}, "decode b4": {}}, [{"kind": "decode", "users": 2, "tokens": 500, "share": 1.0}])
    assert tie == {"decode b1": 0.5, "decode b4": 0.5}  # 2 users sit as far from 1 as from 4: split evenly
    p = kernel_loop.build_profile({"step": {"regimes": [{"batch": 6, "context_tokens": 170000, "wall_ms": 27.0,
                                                         "kernels": [{"name": "_k1_main", "us_per_step": 9000.0}]}]}},
                                  {"cells": cells}, PROBE)
    assert p["regimes"]["decode b6 @170k"]["weight"] == pytest.approx(1.0)  # the only decode regime takes all decode time


def test_decode_windows_at_the_traffics_shapes_read_their_own_histories():
    pytest.importorskip("torch")
    import resin_worker
    pool = resin_worker.text_pool([list(range(1000, 1300)), list(range(2000, 2500))], 50_000)
    six = resin_worker.histories(pool, 6, 12_000)
    assert [len(h) for h in six] == [12_000] * 6
    assert len({tuple(h[:256]) for h in six}) == 6  # no two share a prefix the cache could hand over
    assert resin_worker.histories(pool, 4, 12_000) == six[:4]  # fewer users at the same context: the same histories
    e = _CacheEngine()
    resin_worker.read_histories(e, lambda **kw: kw, six)
    assert len(e.cache) == 6 and e.submit(six[3] + [103]).cached_tokens == 11_776  # all but the last block restored


def test_a_floor_above_the_measured_time_is_unknown_not_a_reason_to_stop():
    """Run 143750's P1: the sparse-attention and MoE sites' floors counted the whole KV pool and every expert's weights,
    of which a call reads a part, so their floors were above their measured times and both were stopped as too small."""
    kv = {"name": "c0", "count": 43, "tensors": [{"name": "x0", "role": "in", "shape": [8, 512], "dtype": "bf16"},
                                                 {"name": "x1", "role": "in", "shape": [4_000_000, 656], "dtype": "uint8"},
                                                 {"name": "y", "role": "out", "shape": [8, 512], "dtype": "bf16"}]}
    res = {"step": {"regimes": [{"batch": 6, "context_tokens": 170000, "wall_ms": 24.0,
                                 "kernels": [{"name": "_k1_main", "us_per_step": 3000.0}]}]},
           "trace": {"sites": [{"site": "k1", "ref": "m:f", "family": "attention",
                                "regimes": {"decode b6 @170k": {"us": 3000.0, "counted": ["_k1_main"], "calls": 43, "shapes": [kv]}}}]}}
    p = kernel_loop.build_profile(res, None, PROBE)
    s = p["sites"][0]
    assert s["floor_above_measured"]["decode b6 @170k"] > 3000.0 and s["floors"]["decode b6 @170k"] == 0.0
    assert s["lost_s_per_h"] == pytest.approx(0.8 * 3600 * 3000 / 24000)  # the whole time (the default decode weight 0.8)
    k = kernel_loop.KernelLoop(_Orch([]))
    gaps = k.rank({**p, "id": "P1", "floor_probed": True})
    assert [g["site"] for g in gaps] == ["k1"]  # open, neither closed nor stopped as too small


def test_a_record_written_by_a_job_thread_is_never_read_as_tampering(tmp_path, monkeypatch):
    """Run 143750 halted at 22:32:30 as ledger_tampered: a lane job's thread wrote its lease's lane-priority decision while
    the main thread checked the anchor between that record and its note. A record and its note are one step now."""
    import threading
    from arc import anchor, ledger
    from arc import orchestrator as O
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setenv("ARC_ANCHOR_HOME", str(tmp_path / "anchors"))
    (tmp_path / "runs" / "r1" / "ledger").mkdir(parents=True)
    o = O.Orchestrator.__new__(O.Orchestrator)
    o.rid, o.anchor = "r1", anchor.Anchor("r1")
    real = ledger.append

    def slow_append(*a, **kw):  # widen the gap between a record and its note, as a busy machine does
        sha = real(*a, **kw)
        __import__("time").sleep(0.002)
        return sha
    monkeypatch.setattr(ledger, "append", slow_append)
    stop, errors = threading.Event(), []

    def writer():
        while not stop.is_set():
            o.rec("decisions", "decision", summary="from a job thread")
    t = threading.Thread(target=writer)
    t.start()
    try:
        for _ in range(200):
            try:
                o.guard()
            except O.Halt as e:
                errors.append(str(e))
                break
    finally:
        stop.set()
        t.join()
    assert errors == []


def test_a_tamper_halt_the_operator_cleared_reopens_the_loop(tmp_path, monkeypatch):
    from arc import ledger, runs
    from arc import orchestrator as O
    o = O.Orchestrator.__new__(O.Orchestrator)
    recs = {"phases": [{"kind": "phase_done", "phase": "loop", "t": "2026-12-03T22:32:30", "result": {"verdict": "ledger_tampered"}}],
            "control": []}
    o.read = lambda stream: recs.get(stream, [])
    o.result = lambda phase: recs["phases"][-1]["result"] if phase == "loop" else None
    assert not o.tamper_cleared()
    recs["control"].append({"kind": "tamper_cleared", "t": "2026-12-03T22:30:00"})  # before the halt: not this one
    assert not o.tamper_cleared()
    recs["control"].append({"kind": "tamper_cleared", "t": "2026-12-03T22:50:00"})
    assert o.tamper_cleared()
    recs["phases"][-1]["result"]["verdict"] = "budget"  # only a tamper halt reopens this way
    assert not o.tamper_cleared()
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    ledger.append("r1", "control", {"kind": "x"})
    (tmp_path / "runs" / "r1" / "spec.json").write_text("{}")  # a run (runs.home_of)
    runs.clear_tamper("r1", "lead", "the orchestrator's own race")
    assert ledger.read("r1", "control")[-1]["kind"] == "tamper_cleared"
    f = tmp_path / "runs" / "r1" / "ledger" / "control.jsonl"
    f.write_text(f.read_text().replace('"x"', '"y"'))  # a record changed: refused
    with pytest.raises(ValueError):
        runs.clear_tamper("r1", "lead", "again")
    assert "tamper_cleared" in runs.OPERATOR_KINDS


def _halted_run(tmp_path, monkeypatch, rid="r1"):
    """A run whose orchestrator froze its anchor at a tamper halt and then wrote its loop verdict and report anyway."""
    from arc import anchor, ledger
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setenv("ARC_ANCHOR_HOME", str(tmp_path / "anchors"))
    a = anchor.Anchor(rid)
    for i in range(3):
        ledger.append(rid, "phases", {"kind": "phase_done", "phase": f"p{i}"})
        a.note("phases")
    ledger.append(rid, "control", {"kind": "run_created"})
    (tmp_path / "runs" / rid / "spec.json").write_text("{}")  # a run (runs.home_of)
    a.commit()
    a.frozen = True  # guard() at the halt
    for kind in ("phase_done", "phase_skipped", "phase_start", "phase_done"):
        ledger.append(rid, "phases", {"kind": kind, "phase": "loop", "result": {"verdict": "ledger_tampered"}})
    return anchor


def test_a_cleared_tamper_halt_is_re_anchored_once_and_later_edits_still_halt(tmp_path, monkeypatch):
    """Run 143750, 2026-12-04 00:26: after the operator's clear the new orchestrator still halted, on the 4 phase records
    the halted one wrote after its anchor froze. The first start after a clear re-anchors to the verified ledger."""
    from arc import ledger, runs
    from arc import orchestrator as O
    anchor = _halted_run(tmp_path, monkeypatch)
    with pytest.raises(anchor.Tampered):
        anchor.Anchor("r1").load()
    runs.clear_tamper("r1", "owner (via lead)", "the orchestrator's own race")
    o = O.Orchestrator.__new__(O.Orchestrator)
    o.rid, o.anchor = "r1", anchor.Anchor("r1")
    o.read = lambda stream: ledger.read("r1", stream)
    o.rebase_after_clear()
    reb = [r for r in ledger.read("r1", "control") if r["kind"] == "anchor_rebased"]
    assert len(reb) == 1 and reb[0]["old"]["phases"]["n"] == 3 and reb[0]["new"]["phases"]["n"] == 7
    assert anchor.Anchor("r1").load() == "committed"
    o.anchor = anchor.Anchor("r1")
    o.rebase_after_clear()  # once per clear
    assert len([r for r in ledger.read("r1", "control") if r["kind"] == "anchor_rebased"]) == 1
    f = tmp_path / "runs" / "r1" / "ledger" / "phases.jsonl"
    f.write_text(f.read_text().replace('"p1"', '"pX"'))  # a real edit, after the rebase
    with pytest.raises(anchor.Tampered):
        anchor.Anchor("r1").load()


def test_a_stream_that_moved_after_the_clear_is_not_re_anchored(tmp_path, monkeypatch):
    from arc import ledger, runs
    from arc import orchestrator as O
    anchor = _halted_run(tmp_path, monkeypatch, "r2")
    runs.clear_tamper("r2", "owner", "the orchestrator's own race")
    ledger.append("r2", "phases", {"kind": "phase_done", "phase": "written after the clear"})  # chains, still refused
    o = O.Orchestrator.__new__(O.Orchestrator)
    o.rid, o.anchor = "r2", anchor.Anchor("r2")
    o.read = lambda stream: ledger.read("r2", stream)
    with pytest.raises(anchor.Tampered, match="changed after the operator cleared the halt: phases"):
        o.rebase_after_clear()
    assert not [r for r in ledger.read("r2", "control") if r["kind"] == "anchor_rebased"]


def test_a_restart_cut_off_attempt_does_not_use_up_the_jobs_own_money():
    """Run 143750, 2026-12-04 00:32: its reference check was charged two restarts' cut-off attempts at their whole box
    lifetimes ($1.4554 + $0.2911 of its $1.7465) and refused with $0 left. Those go to the run, not to the job."""
    from arc import gpu_jobs
    from arc import orchestrator as O
    recs = [{"kind": "job_interrupted", "request": "j1", "usd": 1.4554}, {"kind": "job_interrupted", "request": "j1", "usd": 0.2911},
            {"kind": "job_yielded", "request": "j1", "usd": 0.1}]
    assert O.Orchestrator._yielded_usd(recs, "j1") == pytest.approx(1.8465)  # what the attempts cost: still counted
    assert O.Orchestrator._yielded_usd(recs, "j1", interrupted=False) == pytest.approx(0.1)
    job = {"max_usd": 1.7465 - 0.1, "max_seconds": 900, "gpu": {"count": 1, "type": "H200"}}
    life, cmd = gpu_jobs.limits(job, 4.99 / 3600, 700.0)
    assert cmd >= 900 - 1  # the check runs again with its own time
    src = Path(O.__file__).read_text()
    assert 'have = r["job"]["max_usd"] - self._yielded_usd(recs, rq, interrupted=False)' in src


def test_a_reference_check_that_never_ran_is_run_again_not_counted_as_a_refusal(tmp_path, monkeypatch):
    k = kernel_loop.KernelLoop(_Orch([]))
    recs = []
    k.rec = lambda kind, **kw: recs.append({"kind": kind, **kw})
    k.recs = lambda kind=None: [r for r in recs if kind is None or r["kind"] == kind]
    k.last = lambda kind, **m: next((r for r in reversed(recs) if r["kind"] == kind and all(r.get(a) == b for a, b in m.items())), None)
    monkeypatch.setattr(kernel_loop, "ROOT", tmp_path)
    k.o.dir = tmp_path
    authors, checks = [], []
    k.author = lambda s, base, n, failure: authors.append(n) or ("def reference(x): return x\n", f"ktask-{n + 1}")
    replies = [{"pass": False, "why": "the check's job ended over_budget: $0", "box_status": "over_budget"},
               {"pass": True, "golden": {"ok": True, "checked": 3}, "box_status": "ok"}]
    k.check_reference = lambda s, src, name: checks.append(name) or replies.pop(0)
    k.check_seed = lambda *a: None
    src = k.reference({"site": "dense"}, "base")
    assert src and authors == [0] and checks == ["kt-r0-ref0-dense", "kt-r0-ref0-again1-dense"]
    assert [r["kind"] for r in recs] == ["check_not_run", "reference"]  # no reference_refused, no second author


def test_a_check_that_could_not_run_its_harness_is_not_a_refusal(tmp_path, monkeypatch):
    """Run 1204-013634: the reference check's box ran, but the check ran out of memory building its inputs ("the check
    could not run: OutOfMemoryError"), and both references counted as refused, so every later round refused at once. It
    is tried once more; if it still could not run, the task ends with nothing counted against the reference."""
    k = kernel_loop.KernelLoop(_Orch([]))
    recs = []
    k.rec = lambda kind, **kw: recs.append({"kind": kind, **kw})
    k.recs = lambda kind=None: [r for r in recs if kind is None or r["kind"] == kind]
    k.last = lambda kind, **m: next((r for r in reversed(recs) if r["kind"] == kind and all(r.get(a) == b for a, b in m.items())), None)
    monkeypatch.setattr(kernel_loop, "ROOT", tmp_path)
    k.o.dir = tmp_path
    authors, checks = [], []
    k.author = lambda s, base, n, failure: authors.append(n) or ("def reference(x): return x\n", f"ktask-{n + 1}")
    oom = {"pass": False, "why": "the check could not run: OutOfMemoryError: CUDA out of memory. Tried to allocate 100.39 GiB",
           "box_status": "ok"}
    k.check_reference = lambda s, src, name: checks.append(name) or dict(oom)
    k.check_seed = lambda *a: None
    with pytest.raises(kernel_tasks.TaskError, match="could not run"):
        k.reference({"site": "attn"}, "base")
    assert authors == [0] and checks == ["kt-r0-ref0-attn", "kt-r0-ref0-again1-attn"]  # once more, not twice
    assert [r["kind"] for r in recs] == ["check_not_run", "check_not_run"] and recs[-1]["final"]
    assert not [r for r in recs if r["kind"] == "reference_refused"]
    # an error of the reference itself (run 1204-013634's sparse MLP: a wrong signature) is a refusal, not "not run"
    assert not kernel_loop.not_ran({"box_status": "ok", "why": "the check could not run: TypeError: reference() missing 10 "
                                                                 "required positional arguments: 'gate_weight'"})
    assert kernel_loop.not_ran({"box_status": "over_budget", "why": "x"}) and kernel_loop.not_ran(oom)
    assert kernel_loop.not_ran({"box_status": "ok", "why": "the check could not run: TimeoutExpired: Command '[...]' timed "
                                                            "out after 600 seconds"})  # the box's time, like its memory


# ---- a new kernel serves only the call forms its check covered -----------------------------------------------------------
def test_an_unchecked_call_form_goes_to_the_stock_op(monkeypatch):
    torch = pytest.importorskip("torch")
    import kernel_slots
    import kernel_trace
    monkeypatch.setitem(sys.modules, "kernel_trace", kernel_trace)
    checked = json.dumps([[[4, 8], "float32"], [[8, 3], "float32"]])
    new, stock = (lambda x, w: torch.full((x.shape[0], w.shape[1]), 7.0)), (lambda x, w: x @ w)
    run = kernel_slots.routed("s", kernel_slots.counted("s", new), stock, {checked})
    x, w = torch.ones(4, 8), torch.ones(8, 3)
    assert run(x, w)[0, 0] == 7.0 and kernel_slots.CALLS["s"] == 1  # the checked form: the new kernel
    assert run(torch.ones(5, 8), w)[0, 0] == 8.0 and kernel_slots.FALLBACKS["s"] == 1  # 5 rows: never checked, stock
    assert run(x.double(), w.double())[0, 0] == 8.0 and kernel_slots.FALLBACKS["s"] == 2  # another dtype: stock too


def test_a_task_scores_its_heaviest_forms_once_each_and_records_what_its_check_covers():
    from arc import kernel_tasks
    t = lambda rows: [{"name": "x0", "role": "in", "shape": [rows, 64], "dtype": "bf16"},  # noqa: E731
                      {"name": "y", "role": "out", "shape": [rows, 32], "dtype": "bf16"}]
    regs = {f"decode b{b}": {"weight": 0.1, "shapes": [{"name": f"c{r}", "count": 1, "tensors": t(r)} for r in range(1, 41)]}
            for b in (4, 6)}  # the same 40 forms in two regimes
    cs = kernel_tasks.cases({"site": "s", "regimes": regs})
    assert len(cs) == kernel_tasks.MAX_CASES and len({kernel_tasks.form_key(c) for c in cs}) == len(cs)
    assert all(c["weight"] == pytest.approx(0.2 / 40) for c in cs)  # one form, its two regimes' weight
    assert kernel_tasks.TASK_FORMAT >= 2


def test_the_checks_time_grows_with_its_shapes():
    import types
    from arc import kernel_check
    a = types.SimpleNamespace(timeout=600)
    assert kernel_check.worker_timeout(a, 10, 1) == 600 and kernel_check.worker_timeout(a, 72, 7) == 2016
    big = {"spec.json": json.dumps({"cases": [{}] * 24})}
    assert kernel_loop.KernelLoop.check_seconds(big) == 120 + 4 * 72 * 9 and kernel_loop.KernelLoop.check_seconds({}) == 900


def test_a_site_whose_references_are_used_up_stops_once_and_reopens_with_a_new_task_format():
    from arc import kernel_tasks
    recs = [{"kind": "reference_refused", "site": "dense", "why": "the check's worker timed out"}] * 2  # format 1
    k = kernel_loop.KernelLoop(_Orch(recs))
    assert k.references_used_up("dense") is None  # refused under another format: tried again
    recs += [{"kind": "reference_refused", "site": "dense", "why": "wrong", "task_format": kernel_tasks.TASK_FORMAT}] * 2
    assert k.references_used_up("dense") == "wrong"
    s = {"site": "dense", "us": 10.0, "floor_us": 2.0, "lost_s_per_h": 600.0, "regimes": {"decode b6": {"us": 10.0}},
         "floors": {"decode b6": 2.0}}
    recs.append({"kind": "gap_stopped", "site": "dense", "how": "could_not_run", "by_regime": {"decode b6": [10.0, 2.0]}})
    reopened = []
    k.rec = lambda kind, **kw: reopened.append(kind)
    assert k.ended(s) is None and reopened == ["gap_reopened"]  # stopped under format 1: open again
    recs[-1] = {**recs[-1], "task_format": kernel_tasks.TASK_FORMAT}
    assert k.ended(s) is not None  # stopped under this format: stays stopped


class _RoundsOrch(_Orch):
    """An orchestrator stub whose spec runs the kernel loop for at most 4 measured rounds (run 143750's settings)."""

    def __init__(self, recs):
        super().__init__(recs)
        self.spec = RunSpec.model_validate({"model": "a/b", "kernel_loop": {"enabled": True, "max_rounds": 4,
                                                                            "budget_usd": 400}})
        self.price_h = 4.99

    def read(self, stream):
        return self.recs if stream == "kloop" else []

    def job_cost(self, kind):
        return 1.0

    def engine_job(self, *a, **kw):  # wrapped by the loop so each measurement names its commit; never called here
        raise AssertionError("no engine job in this test")


def _round(n, *verdicts):
    return [{"kind": "round_start", "round": n}, *({"kind": "task_done", "round": n, "verdict": v} for v in verdicts),
            {"kind": "round_done", "round": n}]


def test_rounds_that_measured_nothing_do_not_use_up_max_rounds():
    """Run 143750 (2026-12-04) stopped on max_rounds with 4 rounds whose tasks were all refused: nothing measured, 3,417 s
    per hour open. Only rounds where a task measured a kernel count; all rounds stay capped at ROUND_CAP x max_rounds."""
    recs = [r for n in range(1, 5) for r in _round(n, "refused")]
    k = kernel_loop.KernelLoop(_RoundsOrch(recs))
    gap = {"site": "dense", "why_not": None, "lost_s_per_h": 600.0, "us": 10.0, "floor_us": 2.0}
    assert k.rounds_measured() == 0 and k.stopping(5, {}, [gap]) is None
    recs.append({"kind": "stop", "verdict": "rounds", "commit": "x"})  # what the old count recorded
    assert k.more()  # reopens: no round measured anything
    recs += [r for n in range(5, 9) for r in _round(n, "rejected", "refused")]
    assert k.rounds_measured() == 4 and not k.more()
    assert k.stopping(9, {}, [gap])["verdict"] == "rounds"
    only_refused = [r for n in range(1, 4 * kernel_loop.ROUND_CAP + 1) for r in _round(n, "refused")]
    k2 = kernel_loop.KernelLoop(_RoundsOrch(only_refused))
    assert k2.rounds_capped() and k2.stopping(13, {}, [gap])["verdict"] == "rounds"  # refusals alone still end it


def test_a_site_without_recorded_calls_is_never_tasked():
    """A reference is accepted only when it reproduces the engine's recorded calls, so a site whose calls the tracer did
    not keep (golden missing; run 143750's moe_a2a_transport, a 315 MB workspace) is not tasked: no round is spent on it."""
    traced = {"traced": True, "regimes": {"decode b6": {"shapes": [{"name": "c0"}]}}}
    assert kernel_loop.KernelLoop.why_not({**traced, "golden": "/x/golden.npz"}) is None
    assert "no recorded calls" in kernel_loop.KernelLoop.why_not({**traced, "golden": None})
    assert "no traced shapes" in kernel_loop.KernelLoop.why_not({**traced, "traced": False, "golden": None})
    assert kernel_loop.KernelLoop.why_not(traced) is None  # a site record without the field is judged as before


def test_kb_findings_about_an_op_reach_its_ranking_and_its_task(monkeypatch):
    """Findings whose structured.site names an op (rooflines, levers measured on another model or by a lane, designed
    levers) are listed for that op, newest first, in this run's scope; a KB that cannot be read gives nothing."""
    from arc.kb import store as kb

    def f(i, site, date, family="deepseek_v41"):
        return kb.Finding(id=f"x/{i}", claim=f"claim {i}", kind="fact", scope={"family": family}, evidence=[],
                          date=date, confidence="medium", measured_by="t", structured={"site": site})
    fs = [f(1, "humming_routed_experts", "2026-12-03"), f(2, "humming_routed_experts", "2026-12-04"),
          f(3, "block32_fp8_projection", "2026-12-04"), f(4, "humming_routed_experts", "2026-12-04", family="inkling2")]
    monkeypatch.setattr(kb, "load", lambda: fs)
    o = _RoundsOrch([])
    o.kb_scope = lambda: {"family": "deepseek_v41"}
    k = kernel_loop.KernelLoop(o)
    got = k.kb_for("humming_routed_experts")
    assert [g.split("] ")[1] for g in got] == ["claim 2", "claim 1"]  # its own family only, newest first
    fs.append(kb.Finding(id="x/5", claim="claim 5", kind="fact", scope={"family": "deepseek_v41"}, evidence=[],
                         date="2026-12-05", confidence="medium", measured_by="t",
                         structured={"site": "humming_routed_experts", "kernels": [r"^void humming<"]}))
    assert k.kb_for("void humming<MmaOpClass, Shape<0u, 2304u>>")[0].endswith("claim 5")  # an untraced site, by kernel
    monkeypatch.setattr(kb, "load", lambda: (_ for _ in ()).throw(OSError("unreadable")))
    assert k.kb_for("humming_routed_experts") == []


def test_a_region_floor_counts_the_ops_inside_it_once():
    """Run 143750's routed_experts_ep (a region) had a 57.9 us floor from its own tensors against 28 ms measured, so all
    of its time ranked as lost: its experts read their weights inside it. Its floor is now the larger of its own and its
    direct members' floors (a member inside another member counts once, through that one)."""
    regs = {"d": {"weight": 1.0, "wall_us": 1000.0}}

    def site(name, us, floor, family="moe", inside=()):
        return {"site": name, "family": family, "inside": list(inside), "regimes": {"d": {"us": us}},
                "floors": {"d": floor}, "lost_s_per_h": 0.0, "us": us, "floor_us": floor}
    r = site("R", 200.0, 5.0, family="region")
    sites = [r, site("A", 90.0, 50.0, inside=["R"]), site("B", 60.0, 30.0, inside=["R"]),
             site("C", 40.0, 40.0, inside=["A", "R"])]
    for s in sites:
        s["members"] = kernel_groups.children(sites, s["site"])
    kernel_loop.member_floors(sites, regs)
    assert r["floors"]["d"] == 80.0 and r["floor_from_members"] == {"d": 80.0}  # A + B, not C again
    assert r["lost_s_per_h"] == pytest.approx(3600 * (200.0 - 80.0) / 1000.0)
    big = site("R2", 50.0, 5.0, family="region")
    sites2 = [big, site("A2", 90.0, 90.0, inside=["R2"])]
    for s in sites2:
        s["members"] = kernel_groups.children(sites2, s["site"])
    kernel_loop.member_floors(sites2, regs)
    assert big["floors"]["d"] == 5.0 and "floor_from_members" not in big  # members above the measured time: unknown


def test_a_blind_tests_kar_agents_see_none_of_what_its_authors_may_not(monkeypatch):
    from arc.kb import store as kb
    fs = [kb.Finding(id=f"x/{i}", claim=c, kind="fact", scope={}, evidence=[], date="2026-12-04", confidence="medium",
                     measured_by="t", structured={"site": "attn"}) for i, c in ((1, "plain roofline"), (2, "the far loop: 325 ms"),
                                                                                   (3, "excluded by id"))]
    monkeypatch.setattr(kb, "load", lambda: fs)
    o = _RoundsOrch([])
    o.spec = o.spec.model_copy(update={"kernel_loop": o.spec.kernel_loop.model_copy(update={"blind": {
        "stock_commit": "a" * 40, "stock_paths": ["x"], "deny": [r"far[ _-]?loop"], "kb_exclude": ["x/3"],
        "reason": "r"}})})
    k = kernel_loop.KernelLoop(o)
    assert [g.split("] ")[1] for g in k.kb_for("attn")] == ["plain roofline"]


def _paged_attention(q, k_pool, v_pool, page_table, seqused_k):
    """A synthetic paged attention call (one query row per sequence attends its used keys), as the engine's ops take
    their inputs: queries, the K and V pools (pages x page size x heads x dim), the page table and the used lengths."""
    import torch
    outs = []
    page = k_pool.shape[1]
    for s in range(page_table.shape[0]):
        n = int(seqused_k[s])
        pages = page_table[s, : (n + page - 1) // page].long()
        k = k_pool[pages].reshape(-1, *k_pool.shape[2:])[:n]
        v = v_pool[pages].reshape(-1, *v_pool.shape[2:])[:n]
        w = torch.softmax(torch.einsum("hd,nhd->hn", q[s], k), dim=-1)
        outs.append(torch.einsum("hn,nhd->hd", w, v))
    return torch.stack(outs)


def test_a_paged_call_is_recorded_compacted_and_its_recording_reproduces_it(tmp_path, monkeypatch):
    """Run 1204-013634: a 205,600-page K/V pool (53.9 GB) made every recording too large to keep (no golden, so no
    reference could ever be accepted) and the task's inputs too large to check (an FP32 copy ran out of memory). A paged
    call is recorded with only the pages its table names (sequences x pages, table remapped), and the recording run
    again gives the engine's output."""
    torch = pytest.importorskip("torch")
    import sys
    import types
    from infra.launcher import kernel_trace
    mod = types.ModuleType("toy_paged_ops")
    mod.attn = _paged_attention
    monkeypatch.setitem(sys.modules, "toy_paged_ops", mod)
    monkeypatch.setattr(kernel_trace, "STORE_MIN", 4096)  # the pools go to the store by content, as a real pool would
    g = torch.Generator().manual_seed(0)
    pool_k, pool_v = torch.randn(500, 16, 2, 16, generator=g), torch.randn(500, 16, 2, 16, generator=g)
    table = torch.tensor([[7, 311, 42, 0], [499, 3, -1, -1]], dtype=torch.int32)  # two sequences, padding entries
    used = torch.tensor([50, 20], dtype=torch.int32)
    q = torch.randn(2, 2, 16, generator=g)
    t = kernel_trace.Tracer([{"site": "attn", "ref": "toy_paged_ops:attn", "family": "attention", "phase": "p",
                              "kernels": ["a"]}], tmp_path / "g", graph_cls=type("G", (), {"capture_begin": None,
                                                                                         "capture_end": None, "replay": None}))
    t.install()

    class Engine:
        def step(self):
            return mod.attn(q, pool_k, pool_v, table, used)
    with t.window("decode b2 @4k", Engine()) as e:
        with t.recording("decode b2 @4k"):  # recorded, not counted
            y = e.step()
        e.step()  # the timed pass: counted
    t.remove()
    site = t.result({"regimes": [{"batch": 2, "context_tokens": 4096, "kernels": [{"name": "a", "us_per_step": 5.0}]}]})["sites"][0]
    form = site["regimes"]["decode b2 @4k"]["shapes"][0]["tensors"]
    assert form[1]["shape"] == [8, 16, 2, 16] and form[1]["compacted_from"] == 500 and form[2]["shape"] == [8, 16, 2, 16]
    assert (form[3]["lo"], form[3]["hi"]) == (0, 7)  # the table's values in the compacted pool
    z = np.load(tmp_path / "g" / site["golden"].split("/")[-1])
    assert "c0_x1@ref" in z.files and "c0_x2@ref" in z.files  # the pools by content
    load = lambda k: np.load(tmp_path / "g" / "store" / (json.loads(bytes(z[k]).decode())["sha256"] + ".npy"))  # noqa: E731
    xs = [torch.from_numpy(z["c0_x0"]), torch.from_numpy(load("c0_x1@ref")), torch.from_numpy(load("c0_x2@ref")),
          torch.from_numpy(z["c0_x3"]), torch.from_numpy(z["c0_x4"])]
    assert xs[1].shape[0] == 8 and xs[3].max() < 8
    assert torch.allclose(_paged_attention(*xs), y, atol=1e-6) and torch.allclose(torch.from_numpy(z["c0_y"]), y)
    # the task is written from the compacted form: its random inputs stay in the compacted pool
    cs = kernel_tasks.cases({"site": "attn", "family": "attention", "regimes": {"decode b2 @4k": {
        "weight": 1.0, "shapes": [{"name": "c0", "count": 1.0, "tensors": [
            {"name": "x1", "role": "in", "shape": [500, 4, 2, 8], "dtype": "float32"},
            {"name": "x3", "role": "in", "shape": [2, 4], "dtype": "int32", "lo": 0, "hi": 499}]}]}}})
    assert cs[0]["tensors"][0]["shape"] == [8, 4, 2, 8] and (cs[0]["tensors"][1]["lo"], cs[0]["tensors"][1]["hi"]) == (0, 7)
    assert kernel_trace.compact_form([{"shape": [3, 4], "dtype": "float32", "role": "in"}]) == \
        [{"shape": [3, 4], "dtype": "float32", "role": "in"}]  # not a paged call: as it was


def test_a_form_not_recorded_in_a_regime_is_recorded_past_the_first_calls():
    """The deepest prompt regime is the one that costs (run 1204-013634: 327k), but the first GOLDEN_CALLS calls of an op
    were taken by earlier, shallower regimes. A form not recorded yet in this regime is still recorded, up to
    GOLDEN_FORMS calls."""
    from infra.launcher import kernel_trace
    t = kernel_trace.Tracer([{"site": "attn", "ref": "x:y"}])
    t.golden["attn"] = [None] * kernel_trace.GOLDEN_CALLS
    t._golden_keys["attn"] = {"k", ("k", "prefill 8192 tok @122k")}
    t._window = {"regime": "prefill 8192 tok @327k"}
    assert t._wants("attn", "k")  # the same form, a deeper regime
    t._window = {"regime": "prefill 8192 tok @122k"}
    assert not t._wants("attn", "k")
    t.golden["attn"] = [None] * kernel_trace.GOLDEN_FORMS
    t._window = {"regime": "decode b4 @98k"}
    assert not t._wants("attn", "k")


def test_a_profile_whose_traced_sites_kept_no_calls_is_measured_again_by_a_newer_tracer():
    from infra.launcher import kernel_trace
    old = {"trace_format": 1, "sites": [{"site": "attn", "traced": True, "golden": None},
                                        {"site": "gemm", "traced": True, "golden": "trace/golden_gemm.npz"},
                                        {"site": "k", "traced": False}]}
    assert [s["site"] for s in kernel_loop.KernelLoop.unrecorded(old)] == ["attn"]
    assert kernel_loop.KernelLoop.unrecorded({**old, "trace_format": kernel_trace.TRACE_FORMAT}) == []
    assert [s["site"] for s in kernel_loop.KernelLoop.unrecorded({**old, "trace_format": 2})] == ["gemm"]  # recorded by format 2
    assert kernel_loop.KernelLoop.unrecorded({**old, "source": "v1"}) == []


def test_a_recorded_deep_call_matches_the_engines_own_request_state(tmp_path, monkeypatch):
    """The lead (2026-12-04): a recorded 327k global call's page table and lengths must be the engine's own request state.
    A toy engine with graphs on (replays of a captured call whose buffers the next layer overwrites, as Resin's reuse
    does) and off (the recording pass, as kernel_slots turns the runner's switches off): only the eager pass is
    recorded, and the recording's pages and lengths are the request's, at each depth."""
    torch = pytest.importorskip("torch")
    import sys
    import types
    from infra.launcher import kernel_trace
    mod = types.ModuleType("toy_paged_engine_ops")
    mod.attn = _paged_attention
    monkeypatch.setitem(sys.modules, "toy_paged_engine_ops", mod)
    monkeypatch.setattr(kernel_trace, "STORE_MIN", 4096)
    g0 = torch.Generator().manual_seed(2)
    pool_k, pool_v = torch.randn(500, 16, 2, 16, generator=g0), torch.randn(500, 16, 2, 16, generator=g0)
    q = torch.randn(1, 2, 16, generator=g0)
    t = kernel_trace.Tracer([{"site": "attn", "ref": "toy_paged_engine_ops:attn", "family": "attention", "phase": "p",
                              "kernels": ["a"]}], tmp_path / "g", graph_cls=type("G", (), {"capture_begin": None,
                                                                                         "capture_end": None, "replay": None}))
    t.install()

    class Runner:  # the runner's switches, read at every step (resin.backend.cuda.runner)
        cuda_graph_decode, cuda_graph_prefill = "full", "breakable"

    class Engine:
        def __init__(self, runner):
            self.runner, self.requests = runner, []
            self.buffers = (torch.zeros(1, 4, dtype=torch.int32), torch.zeros(1, dtype=torch.int32))  # a graph's buffers

        def step(self):
            table, used = self.requests[-1]
            if self.runner.cuda_graph_decode == "disabled":  # eager: the op sees the request's own state
                return mod.attn(q, pool_k, pool_v, table, used)
            self.buffers[0].copy_(table)
            self.buffers[1].copy_(used)
            y = _paged_attention(q, pool_k, pool_v, *self.buffers)  # a replay: the traced Python is not called
            self.buffers[0].zero_()  # the next layer reuses the buffers
            self.buffers[1].fill_(-1117798578)
            return y
    runner = Runner()
    worker = {"RUNNER": runner}
    import contextlib

    @contextlib.contextmanager
    def record(regime):  # as kernel_slots.hook installs it
        saved = (runner.cuda_graph_decode, runner.cuda_graph_prefill)
        runner.cuda_graph_decode, runner.cuda_graph_prefill = "disabled", "disabled"
        try:
            with t.recording(regime):
                yield
        finally:
            runner.cuda_graph_decode, runner.cuda_graph_prefill = saved
    worker["RECORD"] = record
    e = Engine(runner)
    states = {"prefill 64 tok @1k": ([7, 311, 42, 0], 50), "prefill 64 tok @2k": ([499, 3, 120, 9], 60)}
    for regime, (pages, n) in states.items():
        e.requests.append((torch.tensor([pages], dtype=torch.int32), torch.tensor([n], dtype=torch.int32)))
        with t.window(regime, e) as eng:
            with worker["RECORD"](regime):
                eng.step()
            for _ in range(3):
                eng.step()  # the timed pass, graphs on
        t.snapshot()
    t.remove()
    assert (runner.cuda_graph_decode, runner.cuda_graph_prefill) == ("full", "breakable")  # put back after each pass
    site = t.result({"regimes": []})["sites"][0]
    assert site["recording"] == {"kept": 2}  # what became of the recording pass's calls, in the result
    z = np.load(tmp_path / "g" / site["golden"].split("/")[-1])
    calls = sorted({k.split("_")[0] for k in z.files}, key=lambda c: int(c[1:]))
    assert len(calls) == 2
    load = lambda k: np.load(tmp_path / "g" / "store" / (json.loads(bytes(z[k]).decode())["sha256"] + ".npy"))  # noqa: E731
    for c, (pages, n) in zip(calls, states.values()):
        pool_c, table_c, used = load(f"{c}_x1@ref"), z[f"{c}_x3"], z[f"{c}_x4"]
        assert int(used[0]) == n  # the request's own length
        need = (n + 15) // 16
        assert np.array_equal(pool_c[table_c[0, :need]], pool_k.numpy()[pages[:need]])  # the request's own pages
        y = _paged_attention(q, pool_k, pool_v, torch.tensor([pages], dtype=torch.int32), torch.tensor([n], dtype=torch.int32))
        assert np.allclose(z[f"{c}_y"], y.numpy(), atol=1e-6)


def test_a_gap_reopened_for_a_new_task_format_is_not_stopped_on_the_old_formats_tasks(tmp_path):
    """Run 1204-013634, 06:26:52: the attention gap was opened again for task format 3 and stopped in the same second,
    "3 tasks in a row could not run", on the three format-2 tasks of 04:53. Tasks count from the last reopening, and a
    stop made on the old count is opened again."""
    k = kernel_loop.KernelLoop(_Orch([]))
    t0, t1 = "2026-12-04T04:53:11-0800", "2026-12-04T06:26:52-0800"
    recs = [{"kind": "task_done", "site": "attn", "verdict": "refused", "t": t0, "reason": "no reference"} for _ in range(3)]
    recs += [{"kind": "gap_reopened", "site": "attn", "t": t1, "task_format": kernel_tasks.TASK_FORMAT},
             {"kind": "gap_stopped", "site": "attn", "how": "could_not_run", "t": t1, "task_format": kernel_tasks.TASK_FORMAT,
              "by_regime": {}}]
    k.recs = lambda kind=None: [r for r in recs if kind is None or r["kind"] == kind]
    k.rec = lambda kind, **kw: recs.append({"kind": kind, "t": "2026-12-04T07:10:00-0800", **kw})
    k.by_regime = lambda s: {}
    assert k.not_run("attn") == []
    assert k.ended({"site": "attn", "us": 1.0, "floor_us": 0.5, "lost_s_per_h": 3097.5}) is None
    assert recs[-1]["kind"] == "gap_reopened" and "before it was opened again" in recs[-1]["summary"]
    assert k.ended({"site": "attn", "us": 1.0, "floor_us": 0.5, "lost_s_per_h": 3097.5}) is None  # open, nothing more
    assert sum(1 for r in recs if r["kind"] == "gap_reopened") == 2


def test_an_orchestrator_jobs_yield_record_is_not_a_lane_jobs():
    """Run 1204-013634, 07:08:59: the run failed with KeyError 'request' summing a lane job's yielded tries: the jobs
    stream also holds the orchestrator's own job_yielded records (job and tag, no request)."""
    from arc import orchestrator as O
    recs = [{"kind": "job_yielded", "job": "resin", "tag": "kt-r3-remeasure2", "summary": "yielded"},
            {"kind": "job_yielded", "request": "j1", "usd": 0.25}, {"kind": "job_interrupted", "request": "j1", "usd": 0.5}]
    assert O.Orchestrator._yielded_usd(recs, "j1") == pytest.approx(0.75)
    assert O.Orchestrator._yielded_usd(recs, "j1", interrupted=False) == pytest.approx(0.25)


def test_the_check_sees_a_written_input_without_dumping_its_inputs():
    """Run 1204-013634: the reference check of the attention site timed out at 600 s; the check converted every input of
    every call to float64 and saved it (two 4.3 GB K/V pools per call, 17 GB each as float64) to see whether the call
    wrote them. It compares a copy taken before the call instead, and keeps only which inputs changed."""
    torch = pytest.importorskip("torch")
    from arc import kernel_check as kc
    a = torch.arange(6.0)
    b = kc._snap(a)
    assert kc._same(b, a)
    a[2] = 7.0
    assert not kc._same(b, a)
    n = torch.tensor([float("nan"), 1.0])
    assert kc._same(kc._snap(n), n)  # a NaN in place is not a write
    want = {"scored|0": {"meta": "float32(2,)", "y1": np.zeros(2), "y2": np.zeros(2)}}
    out = {"c|scored|0|y1": np.zeros(2), "c|scored|0|y2": np.zeros(2)}
    assert kc.judge("c", out, {"c|scored|0": {"meta": "float32(2,)", "changed": []}}, want, {"atol": 0, "rtol": 0}) == []
    assert kc.judge("c", out, {"c|scored|0": {"meta": "float32(2,)", "changed": [1]}}, want,
                    {"atol": 0, "rtol": 0}) == ["scored|0: changed its input 1"]


def test_a_paged_recording_out_of_its_tables_reach_is_dropped():
    """Run 1204-013634's format-2 recordings of captured calls held tables of zeros and used lengths of -1,117,798,578
    (a captured graph's buffers read after its replay, holding another layer's data): no reference could reproduce
    them. Such a call is not recorded."""
    torch = pytest.importorskip("torch")
    from infra.launcher import kernel_trace
    pool = torch.zeros(500, 16, 2, 16)
    good = [torch.zeros(2, 2, 16), pool, pool, torch.tensor([[7, 311, 42, 0], [499, 3, -1, -1]], dtype=torch.int32),
            torch.tensor([50, 20], dtype=torch.int32)]
    assert kernel_trace.paged_valid(good)
    assert not kernel_trace.paged_valid([*good[:4], torch.tensor([-1117798578, 20], dtype=torch.int32)])
    assert not kernel_trace.paged_valid([*good[:4], torch.tensor([65, 20], dtype=torch.int32)])  # past 4 pages x 16
    assert not kernel_trace.paged_valid([*good[:3], torch.tensor([[7, 900, 42, 0], [1, 3, -1, -1]], dtype=torch.int32), good[4]])
    assert kernel_trace.paged_valid([torch.zeros(3, 4)])  # not a paged call


def test_a_refusal_counts_only_on_the_recordings_it_was_judged_on(tmp_path, monkeypatch):
    """Run 1204-013634's attention references were refused against recordings the tracer later dropped as invalid; a
    measurement with new recordings gives the site its tries again."""
    k = kernel_loop.KernelLoop(_Orch([]))
    recs = [{"kind": "reference_refused", "site": "attn", "golden": "old/golden.npz", "task_format": kernel_tasks.TASK_FORMAT,
             "why": "traced call 0: 96411 of 98304 values off", "n": 0, "t": "x"}]
    k.rec = lambda kind, **kw: recs.append({"kind": kind, **kw})
    k.recs = lambda kind=None: [r for r in recs if kind is None or r["kind"] == kind]
    k.last = lambda kind, **m: next((r for r in reversed(recs) if r["kind"] == kind and all(r.get(a) == b for a, b in m.items())), None)
    monkeypatch.setattr(kernel_loop, "ROOT", tmp_path)
    k.o.dir = tmp_path
    authors = []
    k.author = lambda s, base, n, failure: authors.append(n) or ("def reference(x): return x\\n", f"ktask-{n + 1}")
    k.check_reference = lambda s, src, name: {"pass": True, "golden": {"ok": True, "checked": 3}, "box_status": "ok"}
    k.check_seed = lambda *a: None
    assert k.reference({"site": "attn", "golden": "new/golden.npz"}, "base") and authors == [0]  # a fresh first try
    assert recs[-1]["kind"] == "reference"


def test_a_job_stopped_while_waiting_for_gpus_is_cancelled_not_failed():
    """Run 1204-013634: a reference check stopped while it waited for a GPU was judged 'failed' and counted as a refused
    reference. It never ran: cancelled, which the kernel loop does not count against the reference (not_ran)."""
    import inspect
    from arc import orchestrator as O
    src = inspect.getsource(O.Orchestrator.finish_job)
    assert 'startswith("stopped while waiting for GPUs")' in src and kernel_loop.not_ran({"box_status": "cancelled"})
