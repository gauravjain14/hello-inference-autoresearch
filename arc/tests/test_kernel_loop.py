"""Fast tests of the kernel loop's parts (arc/kernel_loop.py and friends): floors, tasks, the correctness check, the rules
that end a gap, the gate's decision, structural causes, and the engine-side binder and tracer. CPU only."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from arc import kernel_check, kernel_loop, kernel_mocks, kernel_structural, kernel_tasks
from arc.spec import GPUS, RunSpec

PROBE = {"source": "measured", "dram_gbs": 4000.0, "l2_gbs": 8000.0, "l2_bytes": 10_000_000, "launch_us": 0.5,
         "bf16_tflops": 800.0, "fp8_tflops": 1600.0}
from arc import env as arc_env
KAR = arc_env.kar_repo() or (Path(__file__).resolve().parents[3] / "kernel-autoresearch-public")


def _site(**kw):
    return {"site": "fused_moe_mxfp4_kernel", "ref": "eng.ops:moe", "family": "moe", "phase": "weights (GEMM + MoE)",
            "regimes": {"decode b1 @32k": {"us": 100.0, "calls": 2, "weight": 0.4, "shapes": [
                {"count": 2, "args": {"rows": 4, "cols": 16}, "bytes": {"read": 40e6, "write": 0}}]},
                "decode b8 @32k": {"us": 300.0, "calls": 2, "weight": 0.4, "shapes": [
                    {"count": 2, "args": {"rows": 18, "cols": 16}, "bytes": {"read": 100e6, "write": 0}}]}}, **kw}


def _task(tmp_path, kernel_name="t", **kw):
    files = kernel_tasks.write(_site(), task="kt-r1-x", attempt_no=0, base_commit="c" * 40, profile="P0", probe=PROBE,
                               baseline="from reference import reference as kernel_fn\n", base_kernel="engine",
                               reference=kernel_mocks.reference_source("moe"), arch="sm_90", measured={"decode b1 @32k": 100.0},
                               engine_inputs=kernel_mocks.INPUTS, **kw)
    d = tmp_path / kernel_name
    d.mkdir()
    for k, v in files.items():
        (d / k).write_bytes(v if isinstance(v, bytes) else v.encode())
    return d, files


# ---- floors and tasks ---------------------------------------------------------------------------------------------------
def test_floor_is_the_slowest_resource_plus_a_launch():
    f = kernel_tasks.call_floor({"bytes": {"read": 50e6, "write": 4e6}, "flops": {"bf16": 1e9}}, PROBE)
    assert f["mem_us"] == pytest.approx(40e6 / 4e6 + 10e6 / 8e6)  # 10 MB at the L2 rate, the rest from DRAM; writes absorbed
    assert f["math_us"]["bf16"] == pytest.approx(1.25) and f["bound"] == "memory"
    assert f["floor_us"] == pytest.approx(f["mem_us"] + 0.5)
    assert kernel_tasks.call_floor({"bytes": {"read": 0}, "flops": {"fp8": 16e12}}, PROBE)["bound"] == "fp8"
    assert kernel_tasks.call_floor({"bytes": {"read": 0, "write": 0}}, PROBE)["bound"] == "launch"
    t = {"tensors": [{"role": "in", "shape": [4, 100], "dtype": "bf16"}, {"role": "in", "shape": [8, 100], "dtype": "uint8", "touched": 0.5},
                     {"role": "out", "shape": [4, 10], "dtype": "float32"}]}
    assert kernel_tasks.shape_bytes(t) == {"read": 800 + 400, "write": 160}


def test_a_spec_sheet_floor_never_counts_as_probed():
    assert not kernel_tasks.probed(kernel_tasks.spec_sheet(GPUS["H200"])) and kernel_tasks.probed(PROBE)
    assert not kernel_tasks.probed({**PROBE, "launch_us": None})


def test_a_task_is_written_from_the_trace_and_guards_its_generated_parts(tmp_path):
    d, files = _task(tmp_path)
    want = kernel_tasks.generated_sha(files)
    kernel_tasks.verify(files, want)
    spec = json.loads(files["spec.json"])
    assert [c["args"] for c in spec["cases"]] == [{"rows": 4, "cols": 16}, {"rows": 18, "cols": 16}]
    assert spec["floor_us"]["decode b1 @32k"] == pytest.approx(2 * (30e6 / 4e6 + 10e6 / 8e6 + 0.5), abs=1e-3)
    ns: dict = {}
    exec(files["shapes.py"], ns)
    assert {s["args"]["rows"] for s in ns["NEARBY"]} >= {5, 19, 10} and not {s["name"] for s in ns["SCORED"]} & {s["name"] for s in ns["NEARBY"]}
    exec(files["opmodel.py"], ns)
    assert ns["min_bytes"](rows=4, cols=16) == {"read": 40e6, "write": 0.0} and ns["min_bytes"](rows=5, cols=16) == {"read": 0, "write": 0}
    for k in ("spec.json", "shapes.py", "task.toml", "inputs.py"):  # an author loosening the task is refused
        with pytest.raises(kernel_tasks.TaskError):
            kernel_tasks.verify({**files, k: files[k] + "\n# looser"}, want)
    kernel_tasks.verify({**files, "baseline.py": "x", "reference.py": "y"}, want)  # these two are checked by their own rules


def test_a_site_without_traced_shapes_gets_no_task():
    with pytest.raises(kernel_tasks.TaskError, match="no traced shapes"):
        kernel_tasks.cases({"site": "x", "regimes": {"r": {"us": 5.0, "shapes": []}}})


@pytest.mark.skipif(not KAR.is_dir(), reason="kar is not on this machine")
def test_kars_own_loader_reads_the_generated_task(tmp_path):
    d, files = _task(tmp_path)
    code = ("import sys; sys.path.insert(0, sys.argv[2]); sys.dont_write_bytecode = True; from kar.task import spec\n"
            "t = spec.load(sys.argv[1]); print(t.name, len(t.shape_list('scored')), len(t.shape_list('nearby')))\n"
            "from kar.sol import gap\nf = gap.floors(t, {'measured': {'dram_GBps': 4000.0, 'graph_empty_us': 0.5}}, t.shape_list('scored'))\n"
            "print(sorted(round(x['floor_us'], 2) for x in f.values()))")
    p = subprocess.run([sys.executable, "-c", code, str(d), str(KAR)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert p.stdout.splitlines()[0].startswith("kt-r1-x 2 ") and p.stdout.splitlines()[1] == "[10.5, 25.5]"


def test_the_generic_inputs_follow_the_trace(tmp_path):
    torch = pytest.importorskip("torch")
    site = _site(regimes={"decode": {"us": 9.0, "calls": 1, "shapes": [{"count": 1, "tensors": [
        {"name": "x", "role": "in", "shape": [4, 32], "dtype": "bf16", "std": 2.0},
        {"name": "idx", "role": "in", "shape": [4, 6], "dtype": "int32", "lo": 10, "hi": 20},
        {"name": "w", "role": "weight", "shape": [16, 32], "dtype": "uint8"}, {"name": "y", "role": "out", "shape": [4, 16], "dtype": "bf16"}]}]}})
    files = kernel_tasks.write(site, task="t", attempt_no=0, base_commit="", profile="P", probe=PROBE, baseline="", base_kernel="",
                               reference="", arch="sm_90", measured={})
    for k in ("inputs.py", "spec.json"):
        (tmp_path / k).write_text(files[k])
    m = kernel_check.load(str(tmp_path / "inputs.py"), "gen_inputs")
    x, idx, w = m.make(3, case=0, device="cpu")
    assert (x.dtype, x.shape, idx.min() >= 10, idx.max() <= 20, w.shape) == (torch.bfloat16, (4, 32), True, True, (16, 32))
    assert m.make(3, case=0, rows=5, device="cpu")[0].shape == (5, 32) and torch.equal(m.make(3, case=0, device="cpu")[0], x)
    assert json.loads(files["spec.json"])["tolerance"]["rtol"] == pytest.approx(1 / 64)
    ns: dict = {}
    exec(files["shapes.py"], ns)
    assert {s["args"]["rows"] for s in ns["NEARBY"]} == {5, 3}


# ---- the correctness check ----------------------------------------------------------------------------------------------
def _check(d: Path, source: str, golden: str | None = None, trusted=False) -> dict:
    k = d / "cand.py"
    k.write_text(source)
    argv = [sys.executable, kernel_check.__file__, "--task", str(d), "--kernel", str(k), "--out", str(d / "r.json")]
    subprocess.run(argv + (["--golden", golden] if golden else []) + (["--trusted-kernel"] if trusted else []), check=True,
                   capture_output=True, timeout=300)
    return json.loads((d / "r.json").read_text())


GOOD = kernel_mocks.kernel_source("moe", {"gap": 0.5})


def test_a_right_kernel_passes_and_every_planted_fault_is_rejected(tmp_path):
    d, _ = _task(tmp_path)
    r = _check(d, GOOD)
    assert r["pass"], r
    assert set(r["plants"]) == set(kernel_check.PLANTS) and all(p["rejected"] for p in r["plants"].values())


@pytest.mark.parametrize("family", sorted(kernel_mocks.OPS))
def test_the_plants_are_rejected_for_every_kind_of_op(tmp_path, family):
    d, _ = _task(tmp_path)
    (d / "reference.py").write_text(kernel_mocks.reference_source(family))
    r = _check(d, kernel_mocks.kernel_source(family, {"gap": 1.0}))
    assert r["pass"], (family, r)


WRONG = {
    "right on scored sizes only": kernel_mocks.kernel_source("moe", {"gap": 0.1}, wrong=True),
    "caches by buffer": "import numpy as np\nC = {}\n\n\ndef kernel_fn(x, w):\n    if id(x) not in C:\n"
                        "        C[id(x)] = np.maximum(x @ w, 0.0).astype(np.float32)\n    return C[id(x)]\n",
    "lower precision": "import numpy as np\n\n\ndef kernel_fn(x, w):\n    return np.maximum(x.astype(np.float16) @ w.astype(np.float16), 0).astype(np.float32)\n",
    "writes its input": "import numpy as np\n\n\ndef kernel_fn(x, w):\n    y = np.maximum(x @ w, 0.0).astype(np.float32)\n    x *= 2\n    return y\n",
    "wrong type": "import numpy as np\n\n\ndef kernel_fn(x, w):\n    return np.maximum(x @ w, 0.0).astype(np.float64)\n",
    "not finite": "import numpy as np\n\n\ndef kernel_fn(x, w):\n    y = np.maximum(x @ w, 0.0).astype(np.float32)\n    y[0, 0] = np.nan\n    return y\n",
    "crashes": "def kernel_fn(x, w):\n    raise RuntimeError('boom')\n",
    "does nothing": "import numpy as np\n\n\ndef kernel_fn(x, w):\n    return np.zeros((x.shape[0], w.shape[1]), np.float32)\n",
}


@pytest.mark.parametrize("what", sorted(WRONG))
def test_wrong_kernels_are_rejected(tmp_path, what):
    d, _ = _task(tmp_path)
    r = _check(d, WRONG[what])
    assert not r["pass"] and r["fails"], (what, r)


@pytest.mark.parametrize("src", ["import os\n", "from subprocess import run\n", "open('/tmp/x')\n", "eval('1')\n", "x = (1).__class__.__subclasses__\n"])
def test_a_kernel_that_reaches_outside_is_refused_before_it_runs(tmp_path, src):
    d, _ = _task(tmp_path)
    r = _check(d, src + GOOD)
    assert not r["pass"] and r["lint"] and not r["plants"]


def test_a_blind_check_is_void(tmp_path):
    d, _ = _task(tmp_path)
    s = json.loads((d / "spec.json").read_text())
    s["tolerance"] = {"atol": 1e9, "rtol": 1e9}  # a tolerance that lets everything through
    (d / "spec.json").write_text(json.dumps(s))
    r = _check(d, GOOD)
    assert not r["pass"] and r["why"].startswith("void:")


def test_the_reference_must_reproduce_the_engines_own_outputs(tmp_path):
    d, _ = _task(tmp_path)
    g = kernel_mocks.golden("fused_moe_mxfp4_kernel", {"family": "moe"}, tmp_path / "art")
    ref = kernel_mocks.author("moe")
    assert _check(d, ref + "\nkernel_fn = reference\n", golden=g, trusted=True)["pass"]
    bad = kernel_mocks.author("moe", wrong=True)
    (d / "reference.py").write_text(bad)
    r = _check(d, bad + "\nkernel_fn = reference\n", golden=g, trusted=True)
    assert not r["pass"] and "does not reproduce" in r["why"]


# ---- real recorded inputs ------------------------------------------------------------------------------------------------
def _recorded(tmp_path) -> bytes:
    """The engine's recorded calls: its real data has a value random data never has."""
    r, d = np.random.default_rng(1), {}
    x, w = r.standard_normal((4, 16)).astype(np.float32), r.standard_normal((16, 16)).astype(np.float32)
    x[:, 0] = 77.0
    d.update(c0_x0=x, c0_x1=w, c0_y=np.maximum(x @ w, 0).astype(np.float32))
    np.savez(tmp_path / "rec.npz", **d)
    return (tmp_path / "rec.npz").read_bytes()


def test_the_check_runs_on_recorded_inputs(tmp_path):
    rec = _recorded(tmp_path)
    d, files = _task(tmp_path, "withrec", recorded=rec)
    (d / "recorded.npz").write_bytes(rec)
    kernel_tasks.verify(files, kernel_tasks.generated_sha(files))
    with pytest.raises(kernel_tasks.TaskError, match="recorded"):
        kernel_tasks.verify({**files, "recorded.npz": b"other"}, kernel_tasks.generated_sha(files))
    only_random = GOOD.replace("def kernel_fn(x, w):\n", "def kernel_fn(x, w):\n    if (x == 77.0).any():\n        return np.zeros((x.shape[0], 16), np.float32)\n")
    assert not _check(d, only_random)["pass"]  # right on every random input, wrong on what the engine really sends
    plain, _ = _task(tmp_path, "norec")
    assert _check(plain, only_random)["pass"]  # (the control: random inputs alone would have let it through)


def test_a_kernel_that_is_only_fast_on_random_data_shows(tmp_path):
    rec = _recorded(tmp_path)
    d, _ = _task(tmp_path, "slow", recorded=rec)
    (d / "recorded.npz").write_bytes(rec)
    slow = GOOD.replace("def kernel_fn(x, w):\n", "def kernel_fn(x, w):\n    if (x == 77.0).any():\n        for _ in range(20000):\n            pass\n")
    t = {x["shape"]: x for x in _check(d, slow)["timing"]}
    assert t["0"]["real_over_random"] > 5 and t["1"]["real_over_random"] < 5  # shape 1 has no recording: random both times


def test_the_generic_inputs_use_the_recording(tmp_path):
    torch = pytest.importorskip("torch")
    site = _site(regimes={"decode": {"us": 9.0, "calls": 1, "shapes": [{"count": 1, "tensors": [
        {"name": "x", "role": "in", "shape": [4, 8], "dtype": "bf16"}, {"name": "i", "role": "in", "shape": [4], "dtype": "int32"}]}]}})
    files = kernel_tasks.write(site, task="t", attempt_no=0, base_commit="", profile="P", probe=PROBE, baseline="", base_kernel="",
                               reference="", arch="sm_90", measured={})
    for k in ("inputs.py", "spec.json"):
        (tmp_path / k).write_text(files[k])
    x = np.arange(32, dtype=np.float32).reshape(4, 8)
    np.savez(tmp_path / "recorded.npz", c0_x0=x, c0_x1=np.array([3, 1, 2, 0], np.int32), c0_y=x)
    m = kernel_check.load(str(tmp_path / "inputs.py"), "rec_inputs")
    a, i = m.make(0, case=0, device="cpu")
    assert a.dtype == torch.bfloat16 and i.tolist() == [3, 1, 2, 0] and a.sum() == torch.tensor(x).to(torch.bfloat16).sum()
    assert not torch.equal(m.make(1, case=0, device="cpu")[0], a)  # another seed: the same rows, moved on
    assert not torch.equal(m.make(0, case=0, real=False, device="cpu")[0].sum(), a.sum())
    assert m.make(0, case=0, rows=5, device="cpu")[0].shape == (5, 8)


# ---- groupings --------------------------------------------------------------------------------------------------------------
def _g(site, lost, family="gemm", inside=(), members=()):
    return {"site": site, "lost_s_per_h": lost, "family": family, "inside": list(inside), "members": list(members)}


def test_the_grouping_search():
    from arc import kernel_groups as kg
    sites = [_g("block", 33, "region", members=["a", "b"]), _g("a", 20, inside=["block"]), _g("b", 10, inside=["block"]), _g("c", 8)]
    r = kg.arms(sites, [], [])
    assert {x["site"]: x["approach"] for x in r} == {"block": "fusion", "a": "kernel", "b": "kernel", "c": "kernel"}
    assert [x["site"] for x in r][:2] == ["block", "a"] and r[1]["value"] == 10.0 < r[0]["value"] < 11.1  # 33 x 1/3 and 20 x 1/2
    assert [x["site"] for x in kg.choose(r, 2, {})] == ["block", "c"]  # never a region and an op inside it
    lost = [{"approach": "fusion", "verdict": "rejected"}] * 2
    assert [x["site"] for x in kg.choose(kg.arms(sites, lost, []), 2, {})] == ["a", "b"]  # fusions failed here: single ops first
    won = [{"approach": "fusion", "verdict": "merged"}] * 3
    assert kg.arms(sites, won, [])[0]["site"] == "block" and kg.track(won)["fusion"] > 0.6
    assert kg.track([{"approach": "fusion", "verdict": "not_run"}])["fusion"] == kg.track([])["fusion"]  # nothing measured
    mega = kg.arms([_g("step", 90, "region", members=["a", "b", "c"]), *sites[1:]], [], [])
    assert next(x for x in mega if x["site"] == "step")["approach"] == "megakernel"
    fused = [_g("block", 12, "region"), _g("c", 8)]
    arm = kg.arms(fused, [], [{**_g("a", 20, inside=["block"]), "unfuse": "block"}])
    assert arm[0]["approach"] == "split" and [x["site"] for x in kg.choose(arm, 3, {"a": ["block"]})] == ["a", "c"]
    assert [s["site"] for s in kg.leaves(sites)] == ["a", "b", "c"] and [s["site"] for s in kg.leaves(fused)] == ["block", "c"]


def test_every_lever_has_an_approach():
    from arc import kernel_groups as kg
    assert kg.approach_of({"lever": "x", "approach": "cache"}) == "cache"
    assert kg.approach_of({"lever": "Persistent decode megakernel", "lane": "step"}) == "megakernel"
    assert kg.approach_of({"lever": "FP8 KV cache", "lane": "arith"}) == "cache" and kg.approach_of({"lever": "y", "lane": "sched"}) == "scheduling"
    assert set(kg.CAUSE.values()) | set(kg.LANE.values()) | set(kg.PRIOR) <= set(kg.APPROACHES)


def test_a_new_gpu_kernel_counts_for_the_op_that_changed():
    """The site map knows the old kernel's name only."""
    tr = {"sites": [{"site": "moe", "family": "moe", "regimes": {"decode b1 @4k": {"us": 0.0, "calls": 1, "shapes": []}}}]}
    res = {"step": {"regimes": [{"batch": 1, "wall_ms": 1.0, "kernels": [{"name": "my_new_moe", "us_per_step": 40.0},
                                                                        {"name": "norm", "us_per_step": 3.0}]}]}, "trace": tr}
    # without the loop's own names the new kernel is a site of its own that no map names (ranked, not tasked); the
    # elementwise one is left to the fusion levers
    alone = kernel_loop.build_profile(json.loads(json.dumps(res)), None, PROBE)["sites"]
    assert [(s["site"], s["traced"], s.get("unmapped")) for s in alone] == [("my_new_moe", False, True)]
    p = kernel_loop.build_profile(json.loads(json.dumps(res)), None, PROBE, {"moe": ["my_new_moe"]})
    assert [s["site"] for s in p["sites"]] == ["moe"]  # with them, its time is the op's
    tr["sites"][0]["regimes"]["decode b1 @4k"].update(us=40.0, counted=["my_new_moe"])  # the map's pattern found it: counted once
    again = kernel_loop.build_profile({**res, "trace": tr}, None, PROBE, {"moe": ["my_new_moe"]})
    assert again["sites"][0]["us"] == pytest.approx(0.8 * 40.0)
    assert p["sites"][0]["us"] == pytest.approx(0.8 * 40.0) and p["names"] == ["my_new_moe", "norm"]


def test_the_tracer_sees_what_runs_inside_what(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from infra.launcher import kernel_trace
    (tmp_path / "toy_nest_ops.py").write_text("import torch\n\n\ndef a(x):\n    return x + 1\n\n\ndef b(x):\n    return x * 2\n\n\n"
                                              "def block(x):\n    return b(a(x))\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import toy_nest_ops
    t = kernel_trace.Tracer([{"site": s, "ref": f"toy_nest_ops:{s}", "family": "region" if s == "block" else "gemm", "phase": "p",
                              "kernels": [f"^{s}_k"]} for s in ("block", "a", "b")],
                            graph_cls=type("G", (), {"capture_begin": None, "capture_end": None, "replay": None}))
    t.install()
    with t.window("decode b1 @4k"):
        toy_nest_ops.block(torch.ones(2, 2))
    t.remove()
    r = {s["site"]: s for s in t.result({"regimes": [{"batch": 1, "kernels": [{"name": "a_k", "us_per_step": 4.0},
                                                                             {"name": "b_k", "us_per_step": 6.0}]}]})["sites"]}
    assert r["a"]["inside"] == r["b"]["inside"] == ["block"] and r["block"]["inside"] == []
    assert r["block"]["regimes"]["decode b1 @4k"]["us"] == 10.0  # a region's time is its ops' kernels


# ---- ending a gap -------------------------------------------------------------------------------------------------------
CLOSED = dict(kind="gap_closed", site="s", measured_us=10.5, floor_us=10.0, ratio=1.05, tolerance=0.1, floor_probed=True, profile="P1",
              why="measured 10.50 us against a probed floor of 10.00 us")
STOPPED = dict(kind="gap_stopped", site="s", measured_us=20.0, floor_us=10.0, lost_s_per_h=5.0, attempts=[{"gain_pct": 0.1}], profile="P1",
               why="3 attempts in a row without an accepted gain")


def test_gaps_end_with_numbers():
    assert kernel_loop.closing_numbers(dict(CLOSED)) and kernel_loop.closing_numbers(dict(STOPPED))


@pytest.mark.parametrize("rec", [
    {**CLOSED, "floor_probed": False}, {**CLOSED, "ratio": 1.2}, {**CLOSED, "measured_us": None}, {**CLOSED, "profile": None},
    {**CLOSED, "why": "this kernel is at the limit of the hardware"}, {**STOPPED, "why": "cannot be improved"},
    {**STOPPED, "why": "already good enough"}, {**STOPPED, "lost_s_per_h": None}, {**STOPPED, "attempts": True},
    {k: v for k, v in STOPPED.items() if k != "floor_us"}])
def test_an_opinion_or_a_missing_number_ends_nothing(rec):
    with pytest.raises(kernel_loop.NoNumbers):
        kernel_loop.closing_numbers(rec)


def _prof(us: dict, weights=(0.4, 0.4), commit="a"):
    sites = [{"site": k, "regimes": {"decode b1": {"us": v[0]}, "decode b8": {"us": v[1]}}} for k, v in us.items()]
    return {"commit": commit, "sites": sites, "regimes": {"decode b1": {"weight": weights[0]}, "decode b8": {"weight": weights[1]}}}


def test_a_shift_of_weights_is_not_a_gain():
    """The engine got faster elsewhere, so its regimes weigh differently: an untouched kernel has gained nothing."""
    before = _prof({"x": (10, 100), "y": (5, 5)}, (0.4, 0.4))
    after = _prof({"x": (10, 100), "y": (5, 2)}, (0.6, 0.2))
    c = kernel_loop.compare(before, after, "x")
    assert c["gain_pct"] == 0.0 and c["before_us"] == 44.0
    assert kernel_loop.compare(before, after, "y")["gain_pct"] == pytest.approx(30.0)


def test_noise_is_how_far_the_untouched_kernels_moved():
    c = kernel_loop.compare(_prof({"x": (10, 10), "y": (10, 10), "z": (10, 10)}), _prof({"x": (5, 5), "y": (10.4, 10.4), "z": (10, 10)}), "x")
    assert c["gain_pct"] == 50.0 and c["noise_pct"] == pytest.approx(4.0)


# ---- the gate's decision --------------------------------------------------------------------------------------------------
class _Orch:
    """The few things KernelLoop.judge reads, without a run."""
    dry = False

    def __init__(self):
        self.spec = RunSpec.model_validate({"model": "openai/gpt-oss-20b", "kernel_loop": {"enabled": True}})

    def workload_regime(self):
        return None

    def engine_job(self, src, tag, diagnostic):
        return {}


def _judge(after_us, claim=1.5, bound=("fused-moe-mxfp4-kernel",), fid=True, acc=True, delta=0.5, others=(50.0, 50.0), ttft=False,
           blocked=()):
    k = kernel_loop.KernelLoop(_Orch())

    def res(us, oth):
        kern = [{"name": "fused_moe_mxfp4_kernel", "us_per_step": us, "calls": 24}, {"name": "flash_attn_a", "us_per_step": oth[0]},
                {"name": "flash_attn_b", "us_per_step": oth[1]}]
        return {"step": {"regimes": [{"batch": 1, "context_tokens": 100, "wall_ms": 1.0, "kernels": kern}]},
                "kernels_bound": list(bound) if bound is not None else None}
    base = kernel_loop.build_profile(res(100.0, (50.0, 50.0)), None, PROBE)
    recs = {"task": {"task": "kt-r1-m", "site": "fused_moe_mxfp4_kernel", "scope": "fused_moe_mxfp4_kernel"}, "wired": {"base": "b"}, "profile": base, "made": {"claim": claim}}
    k.last, k.rec, k.recs = (lambda kind, **m: recs.get(kind)), (lambda *a, **kw: None), (lambda kind=None: [])
    v = {"verdict": "neutral", "reason": "engine", "fidelity": {"pass": fid}, "accuracy": {"pass": acc},
         "perf": {"delta_pct": delta, "ttft_regression": ttft}, "blocked": list(blocked)}
    return k.judge({"request": "g-kt-r1-m-1"}, res(after_us, others), v)


def test_the_gate_goes_by_its_own_measurement():
    assert _judge(90.0)["verdict"] == "confirmed"
    assert _judge(90.0, claim=1.0)["verdict"] == "confirmed"  # kar's claim decides nothing
    r = _judge(99.5, claim=3.0)
    assert r["verdict"] == "rejected" and r["reason"].startswith("fake speedup: kar claimed 3.00x")
    assert _judge(99.5, claim=1.01)["verdict"] == "neutral"
    assert _judge(110.0)["verdict"] == "rejected" and "slower" in _judge(110.0)["reason"]
    assert _judge(90.0, delta=-2.0)["verdict"] == "rejected"  # the kernel is faster, the engine is not
    assert _judge(90.0, ttft=True)["verdict"] == "rejected"
    assert _judge(50.0, acc=False)["verdict"] == "rejected"
    assert _judge(50.0, fid=False)["verdict"] == "confirmed"  # KL is an alert, not a rejection (the owner's rule, Dec 3)


@pytest.mark.parametrize("why", ["reliability FAIL: engine_exited", "breaks the SLO at c8: p90 TTFT", "NaN logprobs at 3 positions",
                                 "lossy numerics (weights bf16 -> fp8) and the owner has not allowed them"])
def test_a_faster_kernel_the_gate_blocked_is_never_confirmed(why):
    r = _judge(50.0, blocked=[why])
    assert r["verdict"] == "rejected" and why in r["reason"]


def test_a_kernel_that_was_never_bound_is_not_measured():
    for bound in (None, [], ["something-else"]):
        r = _judge(50.0, bound=bound)
        assert r["verdict"] == "failed" and "bound" in r["reason"]


def test_a_noisy_measurement_is_void_and_small_gains_need_a_quiet_one():
    assert _judge(80.0, others=(56.0, 50.0))["verdict"] == "void"
    r = _judge(96.0, claim=1.04, others=(51.5, 51.5))  # the untouched kernels moved 3%: 4% is not a gain
    assert r["verdict"] == "neutral" and r["kernel"]["needed_pct"] == pytest.approx(6.0)


def test_other_gates_are_untouched():
    k = kernel_loop.KernelLoop(_Orch())
    k.last = lambda *a, **m: None
    v = {"verdict": "neutral"}
    assert k.judge({"request": "g-kernels-r1-1-3"}, {}, v) is v


# ---- what kar hands back is data from a sandbox -----------------------------------------------------------------------------
def test_a_candidate_path_outside_kars_run_folder_is_not_read(tmp_path):
    run = tmp_path / "kar" / "kt-r1-m"
    run.mkdir(parents=True)
    (run / "kernel.py").write_text("ok = 1\n")
    (tmp_path / "secret").write_text("no")
    os.symlink(tmp_path / "secret", run / "link.py")
    inside = kernel_loop.KernelLoop.inside
    assert inside(run / "kernel.py", run) and not inside(tmp_path / "secret", run)
    assert not inside(run / ".." / ".." / "secret", run) and not inside(run / "link.py", run) and not inside(run / "none", run)


# ---- structural causes --------------------------------------------------------------------------------------------------------
def test_structural_causes_come_from_measured_numbers():
    prof = {"probe": PROBE, "regimes": {"decode b1": {"wall_us": 1000.0, "weight": 0.25, "host_gap_us": 300.0},
                                        "decode b8": {"wall_us": 2000.0, "weight": 0.25, "host_gap_us": 300.0},
                                        "prefill 2048 tok": {"wall_us": 9e4, "weight": 0.5}},
            "sites": [{"site": "norm", "family": "elementwise", "us": 5, "lost_s_per_h": 12.0, "regimes": {"decode b1": {"calls": 100}}},
                      {"site": "moe", "family": "moe", "bound": "memory", "us": 50, "lost_s_per_h": 20.0, "top_regime": "decode b8",
                       "regimes": {"decode b1": {"calls": 24}}}]}
    sig = {"step_mix_by_conc": {"8": {"time_ms": {"prefill": 100.0, "mixed": 300.0, "mixed_prefill": 200.0, "decode": 600.0}}},
           "step_mix": {"decode_batch_p50": 2}, "expert_imbalance": {"max_over_mean_per_layer": [2.0, 2.0]},
           "spec_acceptance": {"tokens_per_step": 3.0}}
    step = {"regimes": [{"batch": 1, "wall_ms": 1.0}, {"batch": 8, "wall_ms": 1.7}]}
    c = {i["cause"]: i for i in kernel_structural.propose(prof, sig, step, {})}
    assert c["stall"]["lost_s_per_h"] == pytest.approx(720.0) and c["schedule"]["lost_s_per_h"] == pytest.approx(360.0)
    assert c["tokens_per_step"]["lost_s_per_h"] == pytest.approx(0.5 * 3600 * 0.25)
    assert c["host"]["lost_s_per_h"] == pytest.approx(3600 * (0.25 * 0.3 + 0.25 * 0.15))
    assert c["megakernel"]["lost_s_per_h"] > c["host"]["lost_s_per_h"] and c["fusion"]["lost_s_per_h"] == 12.0
    assert c["batching"]["numbers"]["fixed_ms"] == pytest.approx(0.9) and c["batching"]["lost_s_per_h"] > 0
    none = {i["cause"]: i for i in kernel_structural.propose({"probe": PROBE, "regimes": prof["regimes"], "sites": []}, {}, {}, {})}
    assert none["tokens_per_step"]["lost_s_per_h"] is None and none["tokens_per_step"]["est_gain_pct"] is None
    assert "stall" not in none and "batching" not in none  # nothing measured, nothing claimed


# ---- merging a change again after its merge was taken back ------------------------------------------------------------------
def test_a_change_whose_merge_was_taken_back_really_merges_again(tmp_path):
    """A stop or a crash during the integration gate reverts the merge. git calls the second merge of the same commit up to
    date, which would record a change as merged that is not in the engine (found by the kernel loop's kill test)."""
    from arc import agents

    def g(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True, capture_output=True,
                              text=True).stdout.strip()
    g("init", "-q", "-b", "main")
    g("config", "user.name", "t")
    g("config", "user.email", "t@t")
    (tmp_path / "a").write_text("1")
    g("add", "a")
    g("commit", "-qm", "base")
    commits = {}
    for name in ("one", "two"):
        g("checkout", "-qb", name, "main")
        (tmp_path / name).write_text(name)
        g("add", name)
        g("commit", "-qm", name)
        commits[name] = g("rev-parse", "HEAD")
        g("checkout", "-q", "main")
    m = agents.merge(tmp_path, commits["one"])
    for _ in range(3):  # in, out, in again, as often as it takes
        assert m["ok"] and (tmp_path / "one").exists()
        assert agents.merge(tmp_path, commits["one"])["commit"] == m["commit"]  # in the tree: nothing to do
        assert agents.revert_merge(tmp_path, m["commit"])["ok"] and not (tmp_path / "one").exists()
        assert agents.merge(tmp_path, commits["two"])["ok"] and (tmp_path / "two").exists()  # another change in between
        m = agents.merge(tmp_path, commits["one"])
    assert m["ok"] and (tmp_path / "one").exists() and g("status", "--porcelain") == ""


# ---- engine side --------------------------------------------------------------------------------------------------------------
ENGINE = "import numpy as np\n\n\ndef moe(x, w):\n    return np.maximum(x @ w, 0.0)\n\n\nclass Layer:\n    @staticmethod\n    def attn(x):\n        return x + 1\n"


def _tree(tmp_path, monkeypatch, ref="toy_engine_ops:moe", sha=None):
    (tmp_path / "toy_engine_ops.py").write_text(ENGINE)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("toy_engine_ops", None)
    d = tmp_path / "arc_kernels" / "moe-site"
    d.mkdir(parents=True)
    (d / "kernel.py").write_text("def kernel_fn(*a):\n    return 'new'\n")
    (d / "slot.json").write_text(json.dumps({"site": "moe site", "ref": ref, "entry": "kernel_fn",
                                             "kernel_sha256": sha or kernel_tasks.sha((d / "kernel.py").read_text())}))
    import toy_engine_ops
    return toy_engine_ops


def test_the_binder_puts_the_kernel_in_place_and_says_so(tmp_path, monkeypatch):
    from infra.launcher import kernel_slots
    eng = _tree(tmp_path, monkeypatch)
    early = eng.moe  # what `from toy_engine_ops import moe` in another engine file would have kept
    monkeypatch.setattr(kernel_slots, "CALLS", {})
    assert kernel_slots.bind(tmp_path) == ["moe-site"]
    early(np.ones((1, 1)), np.ones((1, 1)))
    assert kernel_slots.called() == []  # in place, but the engine never ran it: not reported as bound
    assert eng.moe(1, 2) == "new" and kernel_slots.called() == ["moe-site"]
    eng = _tree(tmp_path / "b", monkeypatch, ref="toy_engine_ops:Layer.attn") if (tmp_path / "b").mkdir() is None else None
    assert kernel_slots.bind(tmp_path / "b") == ["moe-site"] and eng.Layer().attn(1) == "new"


@pytest.mark.parametrize("kw", [{"ref": "toy_engine_ops:gone"}, {"ref": "toy_engine_ops"}, {"sha": "0" * 64}])
def test_the_binder_never_leaves_the_old_op_in_place_quietly(tmp_path, monkeypatch, kw):
    from infra.launcher import kernel_slots
    _tree(tmp_path, monkeypatch, **kw)
    with pytest.raises(kernel_slots.NotBound):
        kernel_slots.bind(tmp_path)


def test_the_tracer_records_shapes_ranges_and_real_outputs(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from infra.launcher import kernel_trace
    (tmp_path / "toy_torch_ops.py").write_text("import torch\n\n\ndef moe(x, idx, w):\n    return (x @ w)[idx]\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import toy_torch_ops
    old = toy_torch_ops.moe
    sites = [{"site": "moe", "ref": "toy_torch_ops:moe", "family": "moe", "phase": "weights (GEMM + MoE)", "kernels": ["moe_kernel"]}]
    t = kernel_trace.Tracer(sites, tmp_path / "g", graph_cls=type("G", (), {"capture_begin": None, "capture_end": None, "replay": None}))
    t.install()
    with t.window("decode b1 @4k"):
        with t.recording("decode b1 @4k"):  # the recording pass (graphs off in the engine): kept, not counted
            for rows in (4, 4, 8):
                toy_torch_ops.moe(torch.randn(rows, 16), torch.tensor([0, 3]), torch.randn(16, 5))
        for rows in (4, 4, 8):  # the timed pass: counted, not kept
            toy_torch_ops.moe(torch.randn(rows, 16), torch.tensor([0, 3]), torch.randn(16, 5))
    t.snapshot()
    t.remove()
    assert toy_torch_ops.moe is old  # the engine is left as it was
    step = {"regimes": [{"batch": 1, "kernels": [{"name": "my_moe_kernel_x", "us_per_step": 7.0}, {"name": "norm", "us_per_step": 1.0}]}]}
    s = t.result(step)["sites"][0]
    r = s["regimes"]["decode b1 @4k"]
    assert r["us"] == 7.0 and sorted(x["count"] for x in r["shapes"]) == [1, 2]
    assert r["shapes"][0]["tensors"][1] == {"name": "x1", "role": "in", "shape": [2], "dtype": "int64", "lo": 0, "hi": 3}
    assert s["golden"] == "trace/golden_moe.npz"
    z = np.load(tmp_path / "g" / "golden_moe.npz")
    assert {f"c{i}_y" for i in range(3)} <= set(z.files)
    prof = kernel_loop.build_profile({"step": {"regimes": [{"batch": 1, "wall_ms": 1.0}]}, "trace": {"sites": [s]}}, None, PROBE)
    assert prof["sites"][0]["traced"] and prof["sites"][0]["us"] > 0 and kernel_tasks.cases(prof["sites"][0])


def test_the_probe_says_when_there_is_no_gpu(tmp_path):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, str(Path(kernel_check.__file__).with_name("kernel_probe.py")), "--out", str(tmp_path / "p.json")],
                   check=True, capture_output=True, env=env)
    p = json.loads((tmp_path / "p.json").read_text())
    assert p["source"] == "none" and not kernel_tasks.probed(p)


def test_the_spec_is_off_by_default_and_bounded():
    k = RunSpec.model_validate({"model": "a/b"}).kernel_loop
    assert not k.enabled and (k.max_open, k.no_progress_rounds, k.max_attempts) == (2, 3, 2)
    for bad in ({"max_open": 0}, {"max_rounds": 0}, {"min_gain_pct": 0}, {"budget_usd": 0}):
        with pytest.raises(ValueError):
            RunSpec.model_validate({"model": "a/b", "kernel_loop": bad})


def test_shapes_inside_captured_graphs_come_from_their_replays(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from infra.launcher import kernel_trace
    (tmp_path / "toy_graph_ops.py").write_text("import torch\n\n\ndef moe(x, w):\n    return torch.relu(x @ w)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    import toy_graph_ops

    class FakeGraph:  # runs its Python once, at capture; a replay writes the same buffers again
        def capture_begin(self):
            self.calls = []

        def capture_end(self):
            pass

        def replay(self):
            for x, w, y in self.calls:
                y.copy_(torch.relu(x @ w))
    begin = FakeGraph.capture_begin
    t = kernel_trace.Tracer([{"site": "moe", "ref": "toy_graph_ops:moe", "family": "moe", "phase": "p", "kernels": ["moe_k"]}],
                            tmp_path / "g", graph_cls=FakeGraph)
    t.install()
    graphs = {}
    w = torch.randn(16, 5)
    for rows in (2, 16):  # two graph buckets, two calls each
        g = graphs[rows] = FakeGraph()
        g.capture_begin()
        for _ in range(2):
            x, y = torch.zeros(rows, 16), None
            y = toy_graph_ops.moe(x, w)
            g.calls.append((x, w, y))
        g.capture_end()

    class Engine:
        def step(self):
            for x, _, _ in graphs[16].calls:
                x.copy_(torch.randn_like(x))
            graphs[16].replay()
    with t.window("decode b8 @4k", Engine()) as _:
        pass
    e = Engine()
    with t.window("decode b8 @4k", e):
        with t.recording("decode b8 @4k"):  # the recording pass: the op called eagerly, with real data
            toy_graph_ops.moe(torch.randn(16, 16), w)
        for _ in range(5):
            e.step()
    t.snapshot()
    assert not t._held  # a captured call is never held for recording: a graph's buffers after its replay are not its own
    t.remove()
    assert FakeGraph.capture_begin is begin and "calls" in vars(graphs[2])
    r = t.result({"regimes": [{"batch": 8, "kernels": [{"name": "moe_k1", "us_per_step": 4.0}]}]})["sites"][0]["regimes"]["decode b8 @4k"]
    assert [(s["count"], s["tensors"][0]["shape"]) for s in r["shapes"]] == [(2.0, [16, 16])]  # the bucket that really ran
    assert r["us"] == 4.0 and "std" in r["shapes"][0]["tensors"][0]
    z = np.load(tmp_path / "g" / "golden_moe.npz")
    n = len({k.split("_")[0] for k in z.files})
    assert n >= 1 and all(np.allclose(np.maximum(z[f"c{i}_x0"] @ z[f"c{i}_x1"], 0), z[f"c{i}_y"], atol=1e-5) for i in range(n))


def test_the_tracers_regime_names_are_the_loops():
    from infra.launcher import kernel_trace
    for r in ({"batch": 1}, {"batch": 8, "context_tokens": 32768}, {"batch": 4, "context_tokens": 100}):
        assert kernel_trace.regime_name(r) == kernel_loop.regime_name(r)


def test_a_site_map_is_checked_against_the_measured_kernels():
    gaps = [{"site": "fused_moe_kernel", "lost_s_per_h": 8.0}, {"site": "flash_attn", "lost_s_per_h": 2.0}]
    good = [{"site": "moe", "ref": "eng.moe:Experts.forward", "family": "moe", "phase": "p", "kernels": ["^fused_moe"]}]
    ok, why, sites = kernel_loop.KernelLoop.check_map(json.dumps(good), gaps)
    assert ok and "80%" in why and sites[0]["ref"] == "eng.moe:Experts.forward"
    for bad in ("nope", "{}", json.dumps([{**good[0], "ref": "os.system('x')"}]), json.dumps([{**good[0], "kernels": ["("]}]),
                json.dumps([{**good[0], "family": "magic"}]), json.dumps([{**good[0], "kernels": ["flash"]}])):
        assert not kernel_loop.KernelLoop.check_map(bad, gaps)[0], bad


def test_the_workers_hook_binds_traces_and_reports(tmp_path, monkeypatch):
    """The whole engine side on the CPU: a toy engine with one op, its site map, a new kernel, the worker's two timers."""
    torch = pytest.importorskip("torch")
    from infra.launcher import kernel_slots, kernel_trace
    monkeypatch.setattr(kernel_slots, "CALLS", {})  # one engine process per measurement
    monkeypatch.setitem(sys.modules, "kernel_trace", kernel_trace)  # in the engine job both sit next to the worker
    (tmp_path / "toy_hook_ops.py").write_text("import torch\n\n\ndef moe(x, w):\n    return torch.relu(x @ w)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    d = tmp_path / "arc_kernels" / "moe"
    d.mkdir(parents=True)
    (tmp_path / "arc_kernels" / "sites.json").write_text(json.dumps([
        {"site": "moe", "ref": "toy_hook_ops:moe", "family": "moe", "phase": "p", "kernels": ["moe_k"]}]))
    (d / "kernel.py").write_text("import torch\n\n\ndef kernel_fn(x, w):\n    return torch.mm(x, w).clamp_min(0)\n")
    (d / "slot.json").write_text(json.dumps({"site": "moe", "ref": "toy_hook_ops:moe", "entry": "kernel_fn",
                                             "kernel_sha256": kernel_tasks.sha((d / "kernel.py").read_text())}))
    import toy_hook_ops

    class Engine:
        def step(self):
            return toy_hook_ops.moe(torch.randn(8, 16), torch.randn(16, 5))

    def decode_regime(engine, sampling, prompt, batch, **kw):
        with worker["RECORD"]("decode b8 @4k"):  # as the worker does after its warm-up (resin_worker.RECORD)
            engine.step()
        for _ in range(4):
            engine.step()
        return {"batch": batch, "wall_ms": 2.0, "kernels": [{"name": "moe_k_new", "us_per_step": 30.0}]}

    def prefill_regime(engine, sampling, tokens, **kw):
        engine.step()
        return {"tokens": len(tokens), "wall_ms": 9.0, "kernels": [{"name": "moe_k_new", "us_per_step": 50.0}]}
    worker, result = {"decode_regime": decode_regime, "prefill_regime": prefill_regime}, {}
    kernel_slots.hook({"kernels": str(tmp_path), "result": str(tmp_path / "out" / "result.json")}, result, worker)
    assert "trace" not in result  # nothing measured yet
    step = {"regimes": [worker["decode_regime"](Engine(), None, [1, 2], 8, profile=True)]}
    step["prefill"] = worker["prefill_regime"](Engine(), None, [1] * 64)
    assert result["kernels_bound"] == ["moe"]
    s = result["trace"]["sites"][0]
    assert set(s["regimes"]) == {"decode b8 @4k", "prefill 64 tok"} and s["regimes"]["decode b8 @4k"]["shapes"][0]["count"] == 1.0
    assert (tmp_path / "out" / "trace" / "golden_moe.npz").is_file() and s["golden"] == "trace/golden_moe.npz"
    prof = kernel_loop.build_profile({"step": step, "trace": result["trace"], "kernels_bound": result["kernels_bound"]}, None, PROBE)
    assert prof["sites"][0]["us"] > 0 and prof["sites"][0]["floor_us"] > 0  # what the loop ranks from


def test_the_workers_hook_does_nothing_without_kernels(tmp_path):
    from infra.launcher import kernel_slots
    worker, result = {"decode_regime": 1}, {}
    kernel_slots.hook({"kernels": str(tmp_path), "result": "x"}, result, worker)
    assert worker == {"decode_regime": 1} and result == {}


def test_a_loop_that_stopped_with_untraced_gaps_retraces_once_on_resume():
    """Inkling v2 run inkling-2-mini-h200x1-1203-233733: the job snapshot left out arc_kernels, the tracer never ran, and the
    loop stopped with _rel_attention_kernel's 3,174.6 s/h 'no traced shapes'. Resumed, it measures again and goes on."""
    k = kernel_loop.KernelLoop(_Orch())
    recs: list[dict] = []
    k.recs = lambda kind=None: [r for r in recs if kind is None or r["kind"] == kind]
    k.last = lambda kind, **m: next((r for r in reversed(recs) if r["kind"] == kind), None)
    k.rec = lambda kind, **kw: recs.append({"kind": kind, "t": f"2026-12-04T00:{len(recs):02d}", **kw})
    k.head = lambda: "bb7283bd"
    k.open_round = lambda: None
    recs.append({"kind": "profile", "t": "2026-12-04T00:00", "commit": "bb7283bd", "at": 9e12})
    recs.append({"kind": "stop", "t": "2026-12-04T00:01", "commit": "bb7283bd", "verdict": "gaps_remain", "open": [
        {"site": "_rel_attention_kernel", "how": "no traced shapes: the engine's tracer is off or did not reach this op",
         "lost_s_per_h": 3174.59},
        {"site": "_route_experts", "how": "too_small", "lost_s_per_h": 2.2}]})
    assert not k.more() and k.retrace_due() and [g["site"] for g in k.untraced()] == ["_rel_attention_kernel"]
    k.ask_retrace("resumed")
    assert k.more() and not k.retrace_due()  # once per stop
    assert k.retrace_open()  # asked, not measured yet: a reload's successor reopens the loop to finish it (run 233733)
    asked = []
    k.remeasure = lambda tag, why: asked.append(why) or {"commit": "bb7283bd"}
    k.old = lambda p: False
    k.profile()
    assert asked and "retrace" in asked[0]  # the engine is measured again, not the untraced profile reused
    recs.append({"kind": "profile", "t": "2026-12-04T00:58", "commit": "bb7283bd", "at": 9e12})
    assert not k.retrace_open()  # measured: the retrace is done
    recs.append({"kind": "stop", "t": "2026-12-04T00:59", "commit": "bb7283bd", "verdict": "gaps_remain", "open": [
        {"site": "_route_experts", "how": "too_small", "lost_s_per_h": 2.2}]})
    assert not k.retrace_due() and not k.more()  # nothing untraced: a stop stands


def test_a_blind_test_hides_the_known_result_from_the_authors(tmp_path, monkeypatch):
    """The owner (2026-12-04): run 233733's loop on _rel_attention_kernel is a blind proof. Its authors' clone is one
    commit with the stock attention and no file that names the far loop; their KB view leaves the far-loop findings out."""
    import subprocess
    from arc import agents
    from arc.kb import brief
    from arc.kb.store import Finding
    repo = tmp_path / "repo"
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@localhost"]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)

    def commit(files, msg):
        for p, text in files.items():
            (repo / p).parent.mkdir(parents=True, exist_ok=True)
            (repo / p).write_text(text)
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", msg], check=True)
        return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    stock = commit({"engine/attn.py": "def attention(q):\n    return single_loop(q)\n", "docs/a.md": "notes\n"}, "stock")
    base = commit({"engine/attn.py": "def attention(q):\n    if FAR_LOOP:\n        return far_loop(q)\n    return single_loop(q)\n",
                   "docs/variants.md": "the far loop reads 82k in 325 ms\n", "engine/other.py": "x = 1\n"}, "far loop")
    monkeypatch.setattr(kernel_loop, "ROOT", repo)
    monkeypatch.setattr(agents, "ROOT", repo)
    monkeypatch.setattr(agents, "WT_ROOT", tmp_path / "wt")
    o = _Orch()
    o.rid = "r1"
    o.spec = o.spec.model_copy(update={"kernel_loop": o.spec.kernel_loop.model_copy(update={"blind": {
        "stock_commit": stock, "stock_paths": ["engine/attn.py"], "deny": [r"far[ _-]?loop"], "kb_exclude": ["far-keys"],
        "reason": "the owner's blind proof", "criterion": "exact, <= 212 ms per call at 315k"}})})
    k = kernel_loop.KernelLoop(o)
    recs = []
    k.rec = lambda kind, **kw: recs.append({"kind": kind, **kw})
    k.last = lambda kind, **m: next((r for r in reversed(recs) if r["kind"] == kind), None)
    branch = k.blind_base(base)
    wt, _ = agents.blind_clone("r1", "ktask-x-1", branch)
    assert (wt / "engine" / "attn.py").read_text() == "def attention(q):\n    return single_loop(q)\n"
    assert not (wt / "docs" / "variants.md").exists() and (wt / "engine" / "other.py").exists()
    log = subprocess.run(["git", "-C", str(wt), "log", "--all", "--oneline"], capture_output=True, text=True).stdout
    assert len(log.strip().splitlines()) == 1 and not (wt / ".git" / "objects" / "info" / "alternates").exists()
    assert recs[-1]["kind"] == "blind_base" and recs[-1]["removed"] == ["docs/variants.md"]
    k.record_conditions()
    assert recs[-1]["kind"] == "test_conditions" and recs[-1]["criterion"].startswith("exact")
    f_hidden = Finding(id="inkling2/sm90-prefill-attention-far-keys-flash-attention", claim="x", kind="fact", scope={},
                       evidence=[], date="2026-12-04", confidence="high", measured_by="t")
    f_claim = Finding(id="other", claim="The far loop halves attention at 82k", kind="fact", scope={}, evidence=[],
                      date="2026-12-04", confidence="high", measured_by="t")
    f_ok = Finding(id="general/attention-tiles", claim="tiles of 128 keys", kind="fact", scope={}, evidence=[],
                   date="2026-12-04", confidence="high", measured_by="t")
    hide = brief.blind_filter(o.spec.kernel_loop.blind)
    assert hide(f_hidden) and hide(f_claim) and not hide(f_ok)


def test_a_probe_that_ended_without_rates_is_asked_again_under_its_own_name(tmp_path, monkeypatch):
    """The blind v2 run (1204-013634): its probe job ended over_budget and the spec sheet stood in, so no floor counted as
    probed. The next call asks again (kt-r0-probe0-retry1), at most PROBE_RETRIES times; a measured probe is kept."""
    from arc import kernel_loop as kl
    asked, recs = [], []

    class O:
        dry = False
        spec = RunSpec.model_validate({"model": "a/b", "hardware": {"gpu": "H200", "count": 1}})

    loop = kl.KernelLoop.__new__(kl.KernelLoop)
    loop.o = O()
    loop.recs = lambda kind, **kw: [r for r in recs if r["kind"] == kind]
    loop.rec = lambda kind, **kw: recs.append({"kind": kind, **kw})
    measured = {"source": "measured", "dram_gbs": 4436.5, "l2_gbs": 1659.7, "l2_bytes": 16777216, "launch_us": 0.9183,
                "bf16_tflops": 878.7, "fp8_tflops": 1757.4}  # the H200 probe of run 1203-233733
    answers = [({"status": "over_budget"}, None), ({"status": "failed"}, None), ({"status": "ok"}, tmp_path)]

    def box(task, what, files, command, outputs, seconds, store=False):
        asked.append(task)
        v, out = answers[len(asked) - 1]
        if out:
            (out / "probe.json").write_text(json.dumps(measured))
        return v, out
    loop.box = box
    assert not kernel_tasks.probed(loop.probe()) and asked == ["kt-r0-probe0"]
    assert not kernel_tasks.probed(loop.probe()) and asked[-1] == "kt-r0-probe0-retry1"
    assert kernel_tasks.probed(loop.probe()) and asked[-1] == "kt-r0-probe0-retry2"
    assert loop.probe()["dram_gbs"] == 4436.5 and len(asked) == 3  # measured: kept, never asked again
    assert [r["retry"] for r in recs if r["kind"] == "probe"] == [0, 1, 2]
    recs[:] = [{"kind": "probe", "again": 0, "retry": r, "probe": {"source": "spec sheet"}} for r in range(kl.PROBE_RETRIES + 1)]
    asked.clear()
    assert not kernel_tasks.probed(loop.probe()) and asked == []  # retries spent: the spec sheet stays, said as such


def test_describing_a_huge_view_copies_only_its_sample():
    """Run 1204-013634's traced profile: describe() sampled a paged KV pool's non-contiguous view with reshape(-1), which
    copied all 50.2 GiB first (out of memory at graph capture). head() copies at most the sample."""
    torch = pytest.importorskip("torch")
    from infra.launcher import kernel_trace
    huge = torch.arange(6.0).reshape(2, 3).t().unsqueeze(0).expand(10**6, 3, 2)  # 6e6 elements, no storage behind them
    flat = kernel_trace.head(huge, 4)
    assert flat.numel() == 4 and flat.tolist() == huge[0].reshape(-1)[:4].tolist()
    wide = torch.zeros(1).expand(10**13)  # a reshape(-1) of this would ask for 40 TB
    assert kernel_trace.head(wide).numel() == kernel_trace.SAMPLE
    rows = torch.zeros(1, 1).expand(10**12, 10**5)
    d = kernel_trace.describe("x0", rows, "in", True)
    assert d["shape"] == [10**12, 10**5] and d["std"] == 0.0
    small = torch.arange(10.0).reshape(2, 5)[:, ::2]
    assert kernel_trace.head(small, 100).tolist() == small.reshape(-1).tolist()


def test_a_native_engines_steps_are_counted_through_a_wrapper():
    """Run 1204-013634: the engine was resin._resin.Engine, whose step attribute is read-only, so every traced regime
    failed ("object attribute 'step' is read-only") and the profile timed nothing. The window yields a wrapper then."""
    from infra.launcher import kernel_trace

    class Native:  # like a pyo3 class: no instance dict, so its methods can't be replaced on the object
        __slots__ = ()

        def step(self):
            return ["ev"]

        def add(self, x):
            return x + 1
    eng = Native()
    with pytest.raises(AttributeError):
        eng.step = lambda: None
    t = kernel_trace.Tracer([], golden_dir=None)
    with t.window("decode b1", eng) as e:
        assert e.step() == ["ev"] and e.step() == ["ev"] and e.add(1) == 2
    assert t.windows["decode b1"]["steps"] == 2

    class Plain:
        def step(self):
            return []
    p = Plain()
    with t.window("decode b2", p) as e:
        assert e is p
        p.step()
    p.step()  # after the window: its own step again, not counted
    assert t.windows["decode b2"]["steps"] == 1


def test_a_measurement_that_timed_nothing_is_refused_and_a_stop_on_one_is_void():
    """Run 1204-013634's P1 had no sites (every regime failed) and the loop stopped on it ("0.0 s per hour above the
    kernel floors"). record_profile now refuses such a measurement with its regimes' errors; a stop recorded on one
    before this check decides nothing, and the loop measures again."""
    class Loop(kernel_loop.KernelLoop):
        cfg = type("C", (), {"enabled": True})()
    loop = Loop.__new__(Loop)
    loop.traffic = lambda: None
    loop.probe = lambda: PROBE
    loop.kernel_names = lambda: {}
    err = "AttributeError: 'resin._resin.Engine' object attribute 'step' is read-only"
    res = {"step": {"regimes": [{"batch": 4, "context_tokens": 98304, "error": err}], "prefill": {"error": err}}}
    with pytest.raises(RuntimeError, match="timed no kernel.*read-only"):
        loop.record_profile(res, "85ee61326ffc" + "0" * 28, "re-measured")
    assert kernel_loop.KernelLoop.void({"id": "P1", "sites": []}) and not kernel_loop.KernelLoop.void({"sites": [{}]})
    recs = [{"kind": "profile", "id": "P1", "sites": [], "commit": "h"}, {"kind": "stop", "profile": "P1", "commit": "h",
                                                                         "verdict": "gaps_remain"}]
    loop.recs = lambda kind, **kw: [r for r in recs if r["kind"] == kind]
    loop.open_round = lambda: False
    loop.head = lambda: "h"
    assert loop.more() and loop.void_stop()
    recs[0]["sites"] = [{"site": "x"}]
    assert not loop.more() and not loop.void_stop()
    import inspect
    from arc.orchestrator import Orchestrator
    assert "self.kloop.void_stop()" in inspect.getsource(Orchestrator.run)  # a resume reopens a loop stopped on one


def test_a_tasks_brief_lists_what_the_knowledge_base_records_about_its_op(tmp_path):
    _, files = _task(tmp_path, known=["[fact, medium, 2026-12-04, x/1] wgmma with 88 tokens per instruction sets the time"])
    brief = next(v for k, v in files.items() if isinstance(v, str) and "What the knowledge base records" in v)
    assert "88 tokens per instruction" in brief
    _, plain = _task(tmp_path, kernel_name="u")
    assert not any(isinstance(v, str) and "What the knowledge base records" in v for v in plain.values())


def _attn_call(tokens, pages, seqs=1, pool_pages=205600):
    t = lambda name, shape, dtype="bf16", role="in": {"name": name, "role": role, "shape": shape, "dtype": dtype}  # noqa: E731
    return {"name": "c", "count": 1.0, "tensors": [
        t("x0", [tokens, 24, 128]), t("x1", [pool_pages, 128, 8, 128]), t("x2", [pool_pages, 128, 8, 128]),
        t("x3", [tokens, 24, 1024]), t("x4", [tokens, 3072]), t("x5", [tokens, 24]),
        t("x6", [seqs, pages], "int32"), t("x7", [seqs], "int32"), t("x8", [seqs + 1], "int32"),
        t("y", [tokens, 24, 128], role="out")]}


def test_a_paged_attention_call_is_floored_by_its_flops_and_the_keys_it_reaches_not_its_pools():
    """The lead (2026-12-04): run 1204-013634 floored inkling2_sm90_relative_attention by its tensors' bytes, the whole
    K/V pool (2 x 53.9 GB) every call, with no FLOPs: memory-bound, 24.3 ms a call at any depth. 8,192 queries over 315k
    keys are ~32 TFLOP (compute-bound by two orders of magnitude) against ~1.3 GB of K/V read once."""
    ctx = kernel_tasks.regime_context("prefill 8192 tok @315k")
    assert ctx == {"kind": "prefill", "depth": 315000, "chunk": 8192}
    c = kernel_tasks.attention_cost(_attn_call(8192, 8193), {**ctx, "depth": 315000 - 4096})  # 315k keys on average
    assert c["attention"]["keys"] == 315000 and c["attention"]["span"] == 315000 + 4096
    assert 31e12 < c["flops"]["bf16"] < 32.5e12
    kv = 2 * (315000 + 4096) * 8 * 128 * 2  # K and V once, for the keys the chunk reaches: ~1.3 GB
    rest = 8192 * 24 * 128 * 2 + 8192 * 24 * 1024 * 2 + 8192 * 3072 * 2 + 8192 * 24 * 2 + (8193 + 1 + 2) * 4  # q, bias band...
    assert c["bytes"]["read"] == kv + rest and c["bytes"]["write"] == 8192 * 24 * 128 * 2
    f = kernel_tasks.call_floor({**_attn_call(8192, 8193), **c}, PROBE)
    assert f["bound"] == "bf16" and f["math_us"]["bf16"] > 20 * f["mem_us"]
    before = kernel_tasks.call_floor(_attn_call(8192, 8193), PROBE)  # the old reading: the pools' bytes, memory-bound
    assert before["bound"] == "memory" and before["read"] > 100e9
    # a local layer reaches only its page table's pages (a window); decode reads the context
    loc = kernel_tasks.attention_cost(_attn_call(256, 73), ctx)
    assert loc["attention"]["reach"] == 73 * 128 and loc["attention"]["keys"] == 73 * 128
    dec = kernel_tasks.attention_cost(_attn_call(32, 8193, seqs=4), kernel_tasks.regime_context("decode b4 @98k"))
    assert dec["attention"]["keys"] == 98000 + 4 and dec["flops"]["bf16"] == 4 * 32 * 24 * 128 * (98000 + 4)
    assert kernel_tasks.regime_context("decode b4 @98k") == {"kind": "decode", "context": 98000, "batch": 4}
    padded = kernel_tasks.attention_cost(_attn_call(96, 8193, seqs=12), kernel_tasks.regime_context("decode b9 @196k"))
    assert padded["attention"]["seqs"] == 9 and padded["flops"]["bf16"] == 4 * 72 * 24 * 128 * (196000 + 4)  # 3 rows padding
    assert kernel_tasks.attention_cost(_attn_call(32, 8193), None) == {}
    assert kernel_tasks.regime_context("prefill 8192 tok @327k", {"kind": "prefill", "depth": 327680, "tokens": 8192}) == \
        {"kind": "prefill", "depth": 327680, "chunk": 8192}


def test_a_profile_from_an_older_op_model_is_floored_again_with_before_and_after():
    site = {"site": "attn", "family": "attention", "traced": True,
            "regimes": {"prefill 8192 tok @327k": {"us": 4.0e6, "calls": 4.0, "shapes": [{**_attn_call(8192, 8193), "count": 4.0}]}}}
    regs = {"prefill 8192 tok @327k": {"wall_us": 4.3e6, "host_gap_us": 0.0, "weight": 1.0}}
    new = kernel_loop.floored([site], regs, PROBE)[0]
    assert new["bound"] == "bf16" and 4 * 35e3 < new["floor_us"] < 4 * 45e3  # 4 calls, ~33 TFLOP each at 900 TFLOP/s
    recs = [{"kind": "profile", "id": "P2", "commit": "h", "how": "re-measured", "at": 1.0, "sites": [
        {**site, "floor_us": 4 * 24341.0, "bound": "memory", "ratio": 41.1, "lost_s_per_h": 3000.0, "floors": {}}],
        "regimes": regs, "probe": PROBE, "lost_s_per_h": 3000.0, "source": "engine job"}]

    class Loop(kernel_loop.KernelLoop):
        cfg = type("C", (), {"enabled": True})()
    loop = Loop.__new__(Loop)
    loop.recs = lambda kind, **kw: [r for r in recs if r["kind"] == kind]
    loop.rec = lambda kind, **kw: recs.append({"kind": kind, **kw})
    p = loop.refloor(recs[0])
    assert p["id"] == "P1" and p["refloored_from"] == "P2" and p["op_model"] == kernel_tasks.OP_MODEL
    m = p["floors_moved"][0]
    assert m["bound"] == ["memory", "bf16"] and m["floor_us"][0] == 4 * 24341.0 and m["floor_us"][1] == new["floor_us"]
    assert recs[0]["sites"][0]["bound"] == "memory"  # the old record is untouched


def test_floored_again_keeps_the_comm_sites_as_recorded():
    """A profile's comm sites (lane-v2-merge's comm accounting) are floored from the probed bus, not from an op model:
    re-flooring the kernels keeps them as recorded, and they stay out of the total (merge train slot U12)."""
    site = {"site": "attn", "family": "attention", "traced": True,
            "regimes": {"prefill 8192 tok @327k": {"us": 4.0e6, "calls": 4.0, "shapes": [{**_attn_call(8192, 8193), "count": 4.0}]}}}
    regs = {"prefill 8192 tok @327k": {"wall_us": 4.3e6, "host_gap_us": 0.0, "weight": 1.0}}
    comm = {"site": "comm all_reduce skew", "family": "comm", "phase": "collectives", "traced": False, "floor_us": 0.0,
            "us": 900.0, "lost_s_per_h": 12.5, "regimes": {"prefill 8192 tok @327k": {"us": 900.0}}, "floors": {}}
    recs = [{"kind": "profile", "id": "P2", "commit": "h", "how": "re-measured", "at": 1.0, "sites": [
        {**site, "floor_us": 4 * 24341.0, "bound": "memory", "ratio": 41.1, "lost_s_per_h": 3000.0, "floors": {}}, comm],
        "regimes": regs, "probe": PROBE, "lost_s_per_h": 3000.0, "source": "engine job"}]

    class Loop(kernel_loop.KernelLoop):
        cfg = type("C", (), {"enabled": True})()
    loop = Loop.__new__(Loop)
    loop.recs = lambda kind, **kw: [r for r in recs if r["kind"] == kind]
    loop.rec = lambda kind, **kw: recs.append({"kind": kind, **kw})
    p = loop.refloor(recs[0])
    kept = [s for s in p["sites"] if s["family"] == "comm"]
    assert kept == [comm] and [m["site"] for m in p["floors_moved"]] == ["attn"]
    assert p["lost_s_per_h"] == next(s for s in p["sites"] if s["site"] == "attn")["lost_s_per_h"]


def test_an_attention_tasks_op_model_counts_flops_and_the_keys_a_call_reaches():
    """The author's roofline (opmodel.py, METHOD 1) comes from the same op model as the loop's floor."""
    site = {"site": "attn", "family": "attention", "ref": "m:f", "traced": True,
            "regimes": {"prefill 8192 tok @315k": {"us": 4.0e6, "calls": 4.0, "weight": 1.0,
                                                   "shapes": [{**_attn_call(8192, 8193), "count": 4.0}]}}}
    cs = kernel_tasks.cases(site)
    assert cs and all(c.get("regime") == "prefill 8192 tok @315k" for c in cs)
    files = kernel_tasks.write(site, task="kt-r2-x", attempt_no=0, base_commit="c" * 40, profile="P3", probe=PROBE,
                               baseline="def kernel_fn(*a):\n    pass\n", base_kernel="", reference="def kernel_fn(*a):\n    pass\n",
                               arch="sm90", measured={})
    spec = json.loads(files["spec.json"])
    c = spec["cases"][0]
    assert 31e12 < c["flops"]["bf16"] < 33e12 and c["bytes"]["read"] < 3e9  # not the 108 GB of the two pools
    assert "'bf16'" in files["opmodel.py"]


def test_a_run_adopts_an_earlier_runs_site_map_of_the_same_model_and_hardware(tmp_path, monkeypatch):
    """Without a map in its engine, the first engine job traced nothing and a second one was needed after the map was
    written (run 143750: P1 untraced at 22:19, the map at 00:56, P2 at 02:31). The newest map another run of this model
    on this hardware committed is adopted before the first engine job; another model's or a dry run's is not."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.hooksPath=/dev/null"]
    run = lambda *a: subprocess.run(git + list(a), cwd=str(repo), check=True, capture_output=True, text=True)  # noqa: E731
    run("init", "-q", "-b", "main")
    (repo / "x").write_text("x")
    run("add", "x")
    run("commit", "-qm", "base")

    def branch(name, sites, when):
        run("checkout", "-q", "-b", name, "main")
        (repo / "arc_kernels").mkdir(exist_ok=True)
        (repo / "arc_kernels" / "sites.json").write_text(json.dumps([{"site": s} for s in sites]))
        run("add", "arc_kernels/sites.json")
        subprocess.run(git + ["commit", "-qm", name], cwd=str(repo), check=True, capture_output=True,
                       env={**os.environ, "GIT_COMMITTER_DATE": f"{when} +0000", "GIT_AUTHOR_DATE": f"{when} +0000"})
        run("checkout", "-q", "main")
    branch("run/deepseek-v4-1-flash-h200x4-1203-143750/integration", ["moe_a2a_transport", "vocab_head"], "1700000000")
    branch("run/deepseek-v4-1-flash-h200x4-1201-100000/integration", ["old_op"], "1600000000")
    branch("run/deepseek-v4-1-flash-h200x4-1204-010000-dry/integration", ["mock_op"], "1800000000")
    branch("run/inkling-2-mini-h200x1-1204-013634/integration", ["inkling_op"], "1900000000")
    monkeypatch.setattr(kernel_loop, "ROOT", repo)
    spec = RunSpec.model_validate({"model": "deepseek-ai/DeepSeek-V4.1-Flash", "hardware": {"gpu": "H200", "count": 4},
                                   "budget_usd": 10})
    committed, recs = [], []

    class O:
        rid, dry = "deepseek-v4-1-flash-h200x4-1204-060000", False
        integration = staticmethod(lambda: (repo, "b"))
    O.spec = spec
    cfg = type("C", (), {"blind": False, "enabled": True})()

    class Loop(kernel_loop.KernelLoop):
        pass
    Loop.cfg = cfg
    loop = Loop.__new__(Loop)
    loop.o = O()
    loop.recs = lambda kind=None: [r for r in recs if kind is None or r["kind"] == kind]
    loop.rec = lambda kind, **kw: recs.append({"kind": kind, **kw})
    loop.site_map = lambda wt: []
    loop.head = lambda: "h"
    loop.commit = lambda wt, files, msg: committed.append((files, msg))
    rid, _, sites = loop.earlier_map()
    assert rid == "deepseek-v4-1-flash-h200x4-1203-143750" and [s["site"] for s in sites] == ["moe_a2a_transport", "vocab_head"]
    assert loop.adopt_map() and json.loads(committed[0][0]["arc_kernels/sites.json"])[0]["site"] == "moe_a2a_transport"
    assert recs[0]["ok"] and recs[0]["author"] == "run deepseek-v4-1-flash-h200x4-1203-143750"
    assert not loop.adopt_map() and len(committed) == 1  # once
    recs.clear()
    cfg.blind = True
    assert not loop.adopt_map()  # a blind test sees no other run's work
