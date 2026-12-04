"""The GPU smoke pass rules (arc/smoke.py, docs/gpu_smoke.md): a run with every record a real smoke run writes passes,
and each check fails on its own defect, alone. Synthetic ledgers in a temp ARC_HOME; no GPU, no Modal.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_smoke.py
"""
from __future__ import annotations

import json

import pytest

from arc import ledger, signing, smoke, spend
from arc.spec import RunSpec, app_name

RID = "gpt-oss-20b-h200x1-1203-020000"
SPEC = {"model": "openai/gpt-oss-20b", "hardware": {"gpu": "H200", "count": 1}, "budget_usd": 10, "timeline_h": 3,
        "workload": {"kind": "fixed", "isl": 1024, "osl": 128, "conc": [1], "duration_s": 60},
        "fidelity": {"accuracy_n": 20}, "lanes": {"agents": "mock", "max_concurrent": 1, "max_iterations": 1},
        "max_rounds": 1}
GATE = "g-sched-r1-1-1"
JOBS = (("reference", "reference"), ("calibration", "agentx"), ("engine", "resin"), (GATE, "resin"))


def _t(minute: int, second: int = 0) -> str:
    return f"2026-12-03T02:{minute:02d}:{second:02d}-0800"


def _point(**kw) -> dict:
    return {"conc": 1, "p90_intvty": 180.5, "p90_ttft": 0.12, "tput_per_gpu": 170.0, "gpu_names": ["NVIDIA H200"], **kw}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    log = tmp_path / "state" / "gpu_leases.jsonl"
    log.parent.mkdir(parents=True)
    monkeypatch.setattr(smoke, "LEASE_LOG", log)
    monkeypatch.setattr(spend, "LEASE_LOG", log)
    return tmp_path


def build(home, *, spec=None, priority=True, engine_gpus=("NVIDIA H200",), engine_mock=False, gate=None,
          sign=True, report=True, report_text=None, spend_usd=2.4, release=True, confirm="ok", ends=("run_done",),
          rounds=(1,)) -> None:
    """A run as `gpu_smoke.py product` leaves it; each keyword plants one defect."""
    d = home / "runs" / RID
    d.mkdir(parents=True)
    (d / "spec.json").write_text(json.dumps(RunSpec.model_validate(spec or SPEC).model_dump()))
    a = ledger.append
    a(RID, "control", {"t": _t(0), "kind": "run_created", "created": 0})
    if priority:
        a(RID, "control", {"t": _t(0), "kind": "priority_set", "priority": "lane", "default": True})
    a(RID, "control", {"t": _t(0), "kind": "orchestrator_start", "pid": 1, "dry": False})
    leases = []
    for i, (tag, job) in enumerate(JOBS):
        app, m = app_name(RID, job), 10 * i + 1
        a(RID, "jobs", {"t": _t(m), "kind": "job_start", "job": job, "tag": tag, "gpu": True, "app": app})
        leases.append({"op": "acquire", "id": f"L{i}", "gpus": 1, "label": f"run-{RID}-{tag}", "pid": 1, "t": _t(m)})
        a(RID, "jobs", {"t": _t(m + 8), "kind": "job_done", "job": job, "tag": tag, "rc": 0, "app_id": f"ap-{i}",
                        "error": None, **({"mock": True} if engine_mock and tag == "engine" else {})})
        looks = [{"at": _t(m + 8, 5)}, {"at": _t(m + 8, 10)}]
        c = {"t": _t(m + 8, 10), "kind": "job_end_confirmed", "app": app, "modal_gone": True,
             "confirmed_from_this_computer": False, "looks": looks}
        if confirm == "person":
            c["confirmed_from_this_computer"] = True
        if confirm == "late":
            c["t"] = _t(m + 9, 30)
        if confirm != "none":
            a(RID, "jobs", c)
        if release:
            leases.append({"op": "release", "id": f"L{i}", "t": _t(m + 8, 20)})
    smoke.LEASE_LOG.write_text("".join(json.dumps(x) + "\n" for x in leases))
    a(RID, "phases", {"t": _t(30), "kind": "phase_done", "phase": "engine", "result": {"gpus": list(engine_gpus)}})
    a(RID, "points", {"t": _t(30), "kind": "agentx_point", "role": "ours", "round": 0, **_point()})
    v = {"kind": "gate_verdict", "request": GATE, "agent": "sched-r1-1", "lane": "sched", "lever": "x", "commit": "c",
         "verdict": "neutral", "reason": "inside +/-3%", "fidelity": {"kl_k3_mean": 0.81},
         "perf": {"delta_pct": 1.4}, "points": [_point()], **(gate or {})}
    v = signing.sign(v) if sign else {**v, "mac": "0" * 64}
    a(RID, "gate", {"t": _t(40), **v})
    for n in rounds:
        a(RID, "loop", {"t": _t(40), "kind": "round_done", "round": n})
    a(RID, "loop", {"t": _t(41), "kind": "stop", "verdict": "max_rounds", "reason": "max_rounds (1) reached"})
    if report:
        (d / "report.md").write_text(report_text if report_text is not None else "# Run\n\nSpend: $2.40 of $10\n")
    a(RID, "phases", {"t": _t(41), "kind": "phase_done", "phase": "report",
                      "result": {"report": f"runs/{RID}/report.md", "spend_usd": spend_usd}})
    for k in ends:
        a(RID, "control", {"t": _t(41), "kind": k})


def failing(home) -> list[str]:
    signing.key(create=True)
    v = smoke.product(RID, SPEC)
    return [c["check"] for c in v["checks"] if not c["ok"]]


def test_a_run_with_every_record_passes(home):
    signing.key(create=True)
    build(home)
    v = smoke.product(RID, SPEC)
    assert v["pass"], [c for c in v["checks"] if not c["ok"]]
    assert [c["check"] for c in v["checks"]] == ["P0", "P1", "P2", "P3", "P4", "P5", "P6"]


@pytest.mark.parametrize("defect, check", [
    ({"spec": {**SPEC, "max_rounds": None}}, "P0"),
    ({"priority": False}, "P0"),  # not created through POST /v1/runs
    ({"engine_gpus": ("NVIDIA H100 80GB HBM3",)}, "P1"),
    ({"engine_gpus": ("NVIDIA H200", "NVIDIA H200")}, "P1"),  # not the spec's GPU count
    ({"engine_mock": True}, "P1"),
    ({"gate": {"verdict": "failed"}}, "P2"),
    ({"gate": {"points": [_point(p90_intvty=float("nan"))]}}, "P2"),
    ({"gate": {"points": []}}, "P2"),
    ({"gate": {"fidelity": {}}}, "P2"),
    ({"sign": False}, "P2"),
    ({"report": False}, "P3"),
    ({"report_text": "# Run\n\n> **Dry run.** simulated\n\nSpend: $0.00 of $10\n"}, "P3"),
    ({"spend_usd": 0.0}, "P4"),
    ({"spend_usd": 11.0}, "P4"),
    ({"confirm": "none"}, "P5"),  # the product has no guard: nothing confirms the app stopped
    ({"confirm": "late"}, "P5"),  # confirmed only after the lease was released
    ({"confirm": "person"}, "P5"),  # a person's word is not Modal's
    ({"ends": ("run_done", "run_failed")}, "P6"),
    ({"ends": ()}, "P6"),
    ({"rounds": (1, 2)}, "P6"),
])
def test_each_check_fails_on_its_own_defect(home, defect, check):
    build(home, **defect)
    assert failing(home) == [check]


def test_a_lease_never_released_fails_spend_and_the_lease_order(home):
    build(home, release=False)  # its owner (pid 1 here) is not a process of ours: an active or lost lease
    assert failing(home) == ["P4", "P5"]


def test_a_check_that_cannot_be_evaluated_fails(home):
    build(home)
    (home / "runs" / RID / "ledger" / "jobs.jsonl").write_text("not json\n")
    signing.key(create=True)
    v = smoke.product(RID, SPEC)
    # the checks that read the jobs stream, and P6, whose ledger check finds the stream's chain broken
    assert [c["check"] for c in v["checks"] if not c["ok"]] == ["P1", "P2", "P5", "P6"]
    assert "could not check: JSONDecodeError" in v["checks"][1]["saw"]


def test_a_broken_ledger_chain_fails(home):
    build(home)
    p = home / "runs" / RID / "ledger" / "decisions.jsonl"
    p.write_text(json.dumps({"rec": {"kind": "decision"}, "prev": "1" * 64, "sha": "2" * 64}) + "\n")
    assert failing(home) == ["P6"]


# ---- the engine's CUDA tests ---------------------------------------------------------------------------------------
FILES = ["tests/test_cuda_slab.py", "models/cuda/tests/test_gpt_oss_cuda.py", "models/cuda/tests/test_glm53_cache.py"]
LINES = ["PASSED tests/test_cuda_slab.py::test_a", "PASSED tests/test_cuda_slab.py::test_b[1-2]",
         "PASSED models/cuda/tests/test_gpt_oss_cuda.py::test_c",
         "SKIPPED [2] models/cuda/tests/test_gpt_oss_cuda.py:40: needs 2 GPUs",
         "SKIPPED [3] models/cuda/tests/test_glm53_cache.py:12: checkpoint not available"]


def _result(**kw) -> dict:
    end = {"modal_gone": True, "confirmed_from_this_computer": False,
           "looks": [{"at": _t(5, 1)}, {"at": _t(5, 6)}]}
    return {"rc": 0, "gpu": "NVIDIA H200", "results": LINES, "last": ["3 passed, 5 skipped in 61.2s (0:01:01)"],
            "src_commit": "a" * 40, "src_clean": True, "lease_id": "T1", "job_end": end, **kw}


def _engine_failing(res: dict, baseline: dict | None = None) -> list[str]:
    v = smoke.engine_tests(res, FILES, baseline)
    return [c["check"] for c in v["checks"] if not c["ok"]]


def test_engine_tests_pass_and_count_per_file(home):
    smoke.LEASE_LOG.write_text(json.dumps({"op": "release", "id": "T1", "t": _t(5, 7)}) + "\n")
    v = smoke.engine_tests(_result(), FILES, {"passed": {"tests/test_cuda_slab.py": 2}})
    assert v["pass"], v["checks"]
    assert v["per_file"]["models/cuda/tests/test_gpt_oss_cuda.py"] == {"passed": 1, "skipped": 2, "failed": 0,
                                                                        "error": 0}


@pytest.mark.parametrize("res, baseline, check", [
    ({"src_clean": False}, None, "E0"),
    ({"src_commit": None}, None, "E0"),
    ({"gpu": "NVIDIA H100 80GB HBM3"}, None, "E1"),
    ({"gpu": "NVIDIA H200\nNVIDIA H200"}, None, "E1"),
    ({"rc": 1}, None, "E2"),
    ({"results": LINES + ["ERROR tests/test_cuda_slab.py::test_z - RuntimeError"]}, None, "E2"),
    ({"last": ["3 passed, 1 failed in 4s"]}, None, "E2"),
    ({"results": LINES[:3]}, None, "E3"),  # a file with no result line was never collected
    ({}, {"passed": {"models/cuda/tests/test_glm53_cache.py": 1}}, "E4"),  # a test that passed now skips
    ({"job_end": None}, None, "E5"),  # lane P's guard not wired in
    ({"job_end": {"modal_gone": True, "looks": [{"at": _t(5, 6)}]}}, None, "E5"),
])
def test_engine_tests_each_check_fails_on_its_own_defect(home, res, baseline, check):
    smoke.LEASE_LOG.write_text(json.dumps({"op": "release", "id": "T1", "t": _t(5, 7)}) + "\n")
    assert _engine_failing(_result(**res), baseline) == [check]


def test_engine_tests_that_only_skip_fail(home):
    smoke.LEASE_LOG.write_text(json.dumps({"op": "release", "id": "T1", "t": _t(5, 7)}) + "\n")
    skipped = LINES[3:] + ["SKIPPED [2] tests/test_cuda_slab.py:9: CUDA is not available"]
    assert _engine_failing(_result(results=skipped, last=["7 skipped in 2s"])) == ["E2", "E4"]


def test_engine_tests_lease_released_before_the_confirmation_fails(home):
    smoke.LEASE_LOG.write_text(json.dumps({"op": "release", "id": "T1", "t": _t(5, 2)}) + "\n")
    assert _engine_failing(_result()) == ["E5"]
