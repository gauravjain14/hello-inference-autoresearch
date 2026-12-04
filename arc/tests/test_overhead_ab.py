"""The step recorder's overhead A/B (resin_worker.overhead_ab) on a stand-in engine (CPU): one engine, the same step
shapes timed with the recorder off and on in the order off, on, on, off per round; only the "on" passes are recorded;
every request is cancelled; each pass reads text it has not read before."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))
import resin_worker as W  # noqa: E402
import step_recorder as sr  # noqa: E402


class Runner:
    def forward(self, plan):
        return types.SimpleNamespace(token_indptr=np.arange(len(plan.sequence_ids) + 1))

    def release(self, ids):
        pass


class Engine:
    """One step: every request still reading takes up to `chunk` prompt tokens, every other one gives a token; each
    step goes through the runner (where the recorder sits)."""

    def __init__(self, runner, chunk):
        self.runner, self.chunk, self.live, self.next, self.prompts = runner, chunk, {}, 0, []
        self.local = self

    def submit(self, ids, sampling_params):
        self.next += 1
        self.live[self.next] = {"left": len(ids), "out": sampling_params.max_output_tokens}
        self.prompts.append(list(ids))
        return types.SimpleNamespace(id=self.next, take_result=lambda: [1])

    def step(self):
        if not self.live:
            return []
        ids = list(self.live)
        self.runner.forward(types.SimpleNamespace(
            phase="BatchPhase.MIXED", sequence_ids=np.array(ids, dtype=np.uint64),
            token_indptr=np.arange(len(ids) + 1, dtype=np.uint32), context_lengths=np.zeros(len(ids), dtype=np.uint32)))
        events = []
        for i in ids:
            r = self.live[i]
            if r["left"] > 0:
                r["left"] -= self.chunk
                continue
            r["out"] -= 1
            events.append(i)
            if r["out"] <= 0:
                del self.live[i]
        return events

    def has_work(self):
        return bool(self.live)

    def cancel(self, lease):
        self.live.pop(lease.id, None)

    def clear_prefix_cache(self):
        pass


def SamplingParams(**kw):
    return types.SimpleNamespace(**kw)


@pytest.fixture
def no_gpu(monkeypatch):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(synchronize=lambda: None, is_available=lambda: False)
    prof = types.ModuleType("torch.profiler")
    prof.ProfilerActivity, prof.profile = None, None
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.profiler", prof)


def test_the_same_shapes_off_and_on_in_one_engine(tmp_path, no_gpu, monkeypatch):
    monkeypatch.setattr(sr, "WRITE_S", 0.02)
    runner = Runner()
    rec = sr.start(str(tmp_path), 0, runner)
    sr.switch(False)
    eng = Engine(runner, chunk=64)
    prompts = [[(7 * i + j) % 997 for j in range(40)] for i in range(30)]
    out = W.overhead_ab(eng, SamplingParams, prompts[0], prompts, {"max_batch": 8, "chunk": 64},
                        {"rounds": 2, "batches": [1, 4, 16], "mixed": [4], "steps": 5, "mixed_steps": 3}, lead=True)
    assert out["order"] == ["off", "on", "on", "off"] * 2
    assert set(out["shapes"]) == {"decode_b1", "decode_b4", "decode_b8", "mixed_b4", "prefill_64"}  # 16: max_batch 8
    for name, s in out["shapes"].items():
        assert len(s["off_ms"]) == 4 and len(s["on_ms"]) == 4 and "diff_pct" in s and "noise_pct" in s, name
    assert not eng.live  # every request cancelled or finished
    readers = [p for p in eng.prompts if len(p) == (3 + 2) * 64]
    assert len(readers) == 8 and len({tuple(p[:64]) for p in readers}) == 8  # a prompt it has not read before, each pass
    rec.close()
    steps = [json.loads(x) for x in (tmp_path / "steps-rank0.jsonl").read_text().splitlines()]
    assert out["recorder"]["steps"] == len(steps) > 0
    assert sr.REC.on is False  # left off


def test_the_job_sends_the_ab_with_the_reference_prompts_as_text_and_no_gate_inputs(monkeypatch, tmp_path):
    from arc.tests.test_engine_layout import _job
    ref = tmp_path / "ref"
    (ref / "oracle").mkdir(parents=True)
    (ref / "oracle.json").write_text("{}")
    (ref / "oracle" / "row0.npz").write_bytes(b"x")
    (ref / "gsm8k.json").write_text(json.dumps({"prompt_ids": [[1, 2, 3]], "golds": ["1"]}))
    (ref / "evals.json").write_text(json.dumps({"sets": [{"name": "math500"}]}))
    ab = {"rounds": 1, "batches": [1]}
    seen, res, _ = _job(monkeypatch, tmp_path / "j", None, count=2,
                        more={"overhead_ab": ab, "oracle_file": str(ref / "oracle.json")})
    assert "args" in seen, res
    a, k = seen["args"], seen["kwargs"]
    assert k["overhead_ab"] == ab and a[4] == {} and a[5]["prompt_ids"] == [[1, 2, 3]] and k["evals"] == {}


def test_the_driver_s_default_arm_is_the_one_gpu_recorder_ab_on_the_launch_pair():
    from infra.launcher import capture_ab
    name, p = capture_ab.arm_params("recorder")
    assert name == "resin" and p["conc"] == [] and p["setting"] == "release" and p["overhead_ab"] == capture_ab.OVERHEAD_AB
    assert p["resin_src"].endswith("release-b49eb730") and p["spec"]["hardware"]["count"] == 1


def test_the_end_to_end_chains_differ_only_in_the_capture_and_are_read_off_on_on_off():
    from arc import fixed_benchmark as fb
    from infra.launcher import capture_ab as ab
    jobs = {f"e2e-{e}-{i}-{s}": ab.arm_params(f"e2e-{e}-{i}-{s}") for e in ("ours", "vllm")
            for i, s in enumerate(ab.E2E_ORDER)}
    for e in ("ours", "vllm"):
        off, on = jobs[f"e2e-{e}-0-off"][1], jobs[f"e2e-{e}-1-on"][1]
        diff = {k for k in {*off, *on} if off.get(k) != on.get(k)} - {"job_suffix"}
        assert diff == ({"capture"} if e == "ours" else {"ref_serve_args", "ref_serve_env"}), (e, diff)
        assert off["spec"]["workload"]["kind"] == "fixed" and off["duration_s"] == ab.E2E_SECONDS
    assert jobs["e2e-ours-1-on"][1]["capture"] == "full" and jobs["e2e-ours-3-off"][1]["capture"] == "off"
    obs, _ = fb.observe_args({})
    assert jobs["e2e-vllm-2-on"][1]["ref_serve_args"][-len(obs):] == obs
    pts = lambda v: {"points": [{"tput_per_gpu": v, "p50_itl": v / 100, "p50_ttft": v / 1000}]}  # noqa: E731
    s = ab.e2e_summary({"e2e-ours-0-off": pts(1000), "e2e-ours-1-on": pts(990), "e2e-ours-2-on": pts(1000),
                        "e2e-ours-3-off": pts(980)})
    assert s["tput_per_gpu"]["off_median"] == 990 and s["tput_per_gpu"]["on_median"] == 995
    assert s["tput_per_gpu"]["noise_pct"] == 2.02 and s["tput_per_gpu"]["diff_pct"] == 0.51


def test_a_resumed_chain_keeps_only_valid_results(tmp_path, monkeypatch):
    from infra.launcher import capture_ab as ab
    monkeypatch.setattr(ab.job, "HOME", tmp_path)
    for arm, res in (("e2e-ours-0-off", {"points": [{"valid": True}]}), ("e2e-ours-1-on", {"error": "stopped"}),
                     ("e2e-ours-2-on", {"points": [{"valid": False}]})):
        d = tmp_path / "runs" / "r" / "jobs" / arm
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(res))
    assert ab.kept_result("r", "e2e-ours-0-off") == {"points": [{"valid": True}]}
    assert ab.kept_result("r", "e2e-ours-1-on") is None and ab.kept_result("r", "e2e-ours-2-on") is None
    assert ab.kept_result("r", "e2e-ours-3-off") is None
