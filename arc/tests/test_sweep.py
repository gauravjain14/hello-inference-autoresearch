"""The exhaustive sweep after an improvement (arc/sweep.py): a gated setting's remaining fixed-benchmark loads and the
reference's missing ones, queued once, with predictions first; tonight's runners recognised as already queued."""
from __future__ import annotations

import pytest

from arc import sweep

LOADS = [1, 2, 4, 8, 16, 32, 64, 128]
SPEC = {"model": "thinkingmachines/Inkling-2-Mini"}
SLUG = "inkling-2-mini"


class Led:
    def __init__(self):
        self.s: dict[str, list] = {}

    def record(self, stream, rec):
        self.s.setdefault(stream, []).append({"t": f"2026-12-04T05:{len(self.s.get(stream, [])):02d}:00-0800", **rec})
        return f"sha-{stream}-{len(self.s[stream])}"

    def read(self, stream):
        return list(self.s.get(stream, []))


def start(led, engine, conc, setting=None):
    label = (f"lane-bench-fixed-{SLUG}-resin-{setting}-c{conc}" if engine == "resin"
             else f"lane-bench-fixed-{SLUG}-vllm-c{conc}-baseline")
    led.record("benchmark", {"kind": "load_start", "benchmark": "fixed", "engine": engine, "conc": conc, "label": label})


def done(led, engine, conc, setting=None, gate="passed", tput=1000.0, valid=True, measured=True):
    rec = {"kind": "load_done", "benchmark": "fixed", "engine": engine, "conc": conc,
           "measured": "measured" if measured else "not measured",
           "points": [{"conc": conc, "tput_per_gpu": tput, "p90_intvty": 10.0, "p90_ttft": 100.0, "valid": valid}]
           if measured else [], "named_setting": {"name": setting, "gate": gate} if setting else None}
    led.record("benchmark", rec)
    return {**rec, "t": led.read("benchmark")[-1]["t"]}


def run_hook(led, rec, procs=(), monkeypatch=None):
    spawned = []
    got = sweep.after_load("r", SPEC, rec, led.record, led.read,
                           spawn=lambda rid, e, s, c: spawned.append((e, s, c)) or {"pid": 1, "unit": "u"},
                           procs=list(procs), loads=LOADS)
    return got, spawned


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv("ARC_SWEEP", "on")


def test_a_gated_settings_first_load_queues_the_rest_and_the_missing_reference_loads():
    led = Led()
    for c, t in ((16, 10000.0), (1, 900.0), (64, 20000.0)):
        start(led, "vllm", c)
        done(led, "vllm", c, tput=t)
    start(led, "resin", 16, "s1")
    rec = done(led, "resin", 16, "s1", tput=5000.0)
    got, spawned = run_hook(led, rec)
    assert [c for e, s, c in spawned if e == "resin"] == [1, 64, 2, 4, 8, 32, 128]  # the file's order, 16 recorded
    assert [c for e, s, c in spawned if e == "vllm"] == [2, 4, 8, 32, 128]  # 16, 1, 64 have valid reference records
    preds = led.read("predictions")
    assert len(preds) == 12 and all(p["source"] == "arc.sweep" for p in preds)
    p1 = next(p for p in preds if p["engine"] == "resin" and p["conc"] == 1)
    assert p1["tput_per_gpu"] == 450.0 and "reference's own ratio" in p1["how"]  # 5000 x 900 / 10000
    plan = led.read("sweep")[0]
    assert plan["kind"] == "sweep_planned" and plan["ours"]["16"] == "recorded" and plan["reference"]["1"] == "recorded"
    assert len(plan["started"]) == 12 and plan["loads"] == [16, 1, 64, 2, 4, 8, 32, 128]


def test_predictions_are_written_before_any_runner_starts():
    led = Led()
    order = []
    rec = done(led, "resin", 16, "s1")
    sweep.after_load("r", SPEC, rec, lambda s, r: order.append(s) or led.record(s, r), led.read,
                     spawn=lambda *a: order.append("spawn") or {}, procs=[], loads=LOADS)
    first_spawn = order.index("spawn")
    assert order[first_spawn - 1] == "predictions" and order[0] == "predictions"
    assert order.count("predictions") == order.count("spawn") == 15


def test_tonights_runners_count_as_queued():
    """The sched lane's sweep: one runner per load, each wrote its load_start; others are still waiting in their own
    processes. The hook starts none of them again."""
    led = Led()
    for c in (1, 2, 4, 8, 32):
        start(led, "resin", c, "release-farfa-fsl-tier")
    for c in LOADS:
        start(led, "vllm", c)
    rec = done(led, "resin", 16, "release-farfa-fsl-tier")
    procs = [("resin", "release-farfa-fsl-tier", 64), ("resin", "release-farfa-fsl-tier", 128)]
    got, spawned = run_hook(led, rec, procs)
    assert spawned == []
    plan = led.read("sweep")[0]
    assert set(plan["ours"].values()) == {"running", "recorded"} and set(plan["reference"].values()) == {"running"}


def test_a_setting_whose_gate_has_not_passed_queues_nothing_until_it_has():
    led = Led()
    rec = done(led, "resin", 16, "s1", gate="waiting")
    got, spawned = run_hook(led, rec)
    assert spawned == [] and got["planned"] is None and "not passed" in got["why"] and "sweep" not in led.s
    rec2 = done(led, "resin", 1, "s1", gate="passed")  # a later load, after the gate passed
    got, spawned = run_hook(led, rec2)
    assert got["planned"]["ours"]["16"] == "recorded" and got["planned"]["ours"]["1"] == "recorded"
    assert sorted(c for e, s, c in spawned if e == "resin") == [2, 4, 8, 32, 64, 128]


def test_a_sweep_is_planned_once():
    led = Led()
    rec = done(led, "resin", 16, "s1")
    run_hook(led, rec)
    rec2 = done(led, "resin", 1, "s1")
    got, spawned = run_hook(led, rec2)
    assert spawned == [] and "already planned" in got["why"] and len(led.read("sweep")) == 1


def test_diagnostic_and_reference_loads_plan_nothing():
    led = Led()
    diag = done(led, "resin", 16, "s1")
    diag["diagnostic"] = "capture full"
    assert run_hook(led, diag)[1] == []
    assert run_hook(led, done(led, "vllm", 16))[1] == []
    assert "sweep" not in led.s


def test_an_invalid_reference_record_is_measured_again():
    led = Led()
    done(led, "vllm", 1, valid=False)
    rec = done(led, "resin", 16, "s1")
    run_hook(led, rec)
    assert led.read("sweep")[0]["reference"]["1"].startswith("queued")


def test_the_sweep_is_done_when_every_planned_load_has_landed_and_status_reads_it():
    led = Led()
    rec = done(led, "resin", 16, "s1")
    run_hook(led, rec)
    assert sweep.status(led.read)["s1"]["done"] is None
    for c in LOADS:
        if c != 16:
            done(led, "resin", c, "s1")
        done(led, "vllm", c, tput=2000.0, measured=c != 128)  # the reference's 128 failed: done, listed as failed
    assert sweep.close(led.read, led.record) == ["s1"]
    d = led.read("sweep")[-1]
    assert d["kind"] == "sweep_done" and d["failed"] == [["vllm", None, 128]]
    assert next(x for x in d["loads"] if x["conc"] == 1)["reference"]["tput_per_gpu"] == 2000.0
    s = sweep.status(led.read)["s1"]
    assert s["done"]["kind"] == "sweep_done" and s["loads"][1] == {"ours": "recorded", "reference": "recorded"}
    assert sweep.close(led.read, led.record) == []


def test_with_the_sweep_off_the_plan_is_recorded_and_nothing_starts(monkeypatch):
    monkeypatch.setenv("ARC_SWEEP", "off")
    led = Led()
    got, spawned = run_hook(led, done(led, "resin", 16, "s1"))
    assert spawned == [] and led.read("sweep")[0]["started"].startswith("not started")


def test_labels_name_engine_setting_and_load():
    assert sweep.key_of({"kind": "load_start", "engine": "resin", "conc": 32,
                         "label": "lane-bench-fixed-inkling-2-mini-resin-release-farfa-fsl-tier-c32"}) == \
        ("resin", "release-farfa-fsl-tier", 32)
    assert sweep.key_of({"kind": "load_start", "engine": "vllm", "conc": 16,
                         "label": "lane-bench-fixed-inkling-2-mini-vllm-c16-baseline"}) == ("vllm", None, 16)
    assert sweep.key_of({"kind": "load_start", "engine": "resin", "conc": 16,
                         "label": "lane-bench-fixed-inkling-2-mini-resin-release-c16-capture-full"}) is None


def test_the_runner_calls_the_sweep_after_each_scored_load_and_records_a_failure(monkeypatch):
    from arc import fixed_bench_run as fbr
    from arc import sched_loop
    from arc.spec import RunSpec
    spec = RunSpec.model_validate({"model": SPEC["model"], "revision": "ed40e7da625f594fc9c4990f5f66be24873c22d7",
                                   "hardware": {"gpu": "H200", "count": 1},
                                   "workload": {"kind": "agentx", "mode": "official", "conc": [16]}}).model_dump()
    res = {"app_id": "ap-1", "points": [{"conc": 16, "tput_per_gpu": 1.0}], "named_setting": {"name": "release",
                                                                                               "gate": "passed"}}
    monkeypatch.setattr(sched_loop, "after_load", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(sweep, "after_load", lambda rid, spec, done, record, read: calls.append(done["conc"]) or {})
    led = Led()
    fbr.run("r", spec, "resin", "fixed", [16], job_fn=lambda rid, j: res, log=lambda *a: None, record=led.record,
            read=led.read, setting="release")
    assert calls == [16]

    def boom(*a):
        raise RuntimeError("no settings file")
    monkeypatch.setattr(sweep, "after_load", boom)
    fbr.run("r", spec, "resin", "fixed", [16], job_fn=lambda rid, j: res, log=lambda *a: None, record=led.record,
            read=led.read, setting="release")
    assert [r["why"] for r in led.read("benchmark") if r["kind"] == "sweep_not_run"] == ["RuntimeError: no settings file"]
