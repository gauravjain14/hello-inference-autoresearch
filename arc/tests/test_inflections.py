"""Turning points read from a ledger: merges that change the approach, refusals, undone merges, and the live release."""
from __future__ import annotations

import pytest

from arc import inflections, ledger


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (tmp_path / "runs" / "r" / "ledger").mkdir(parents=True)
    return "r"


def _merge(rid, name, lane, n, verdict="confirmed", tput=100.0, **kw):
    ledger.append(rid, "levers", {"kind": "lever_proposed", "lever": name, "lane": lane, "evidence": f"gap {n}", **kw})
    ledger.append(rid, "loop", {"kind": "integration", "round": n, "merged": [name], "commit": f"c{n}", "verdict": verdict,
                                "reason": "p90 interactivity +10.0%; no fidelity regression",
                                "result": {"points": [{"conc": 8, "tput_per_gpu": tput, "p90_intvty": 1.0}]}})


def test_a_turning_point_is_a_merge_whose_approach_differs(run):
    _merge(run, "Faster attention kernel", "kernels", 1)
    _merge(run, "Faster MoE kernel", "kernels", 2, tput=120.0)
    _merge(run, "Fused gate+top-k MoE pipeline", "kernels", 3, tput=150.0)
    _merge(run, "Rewrite the drafter head", "specdec", 4, tput=180.0)
    d = inflections.inflections(run)
    assert [(e["turning"], e["approach"]) for e in d["events"]] == [(True, "kernel"), (False, "kernel"), (True, "fusion"), (True, "drafter")]
    assert [e.get("from_title") for e in d["events"] if e["turning"]] == ["Template engine", "Single kernel", "Kernel fusion"]
    assert d["events"][2]["points"][0]["tput_per_gpu"] == 150.0 and d["events"][2]["why"] == "gap 3"


def test_a_lever_can_name_its_own_approach_and_is_then_not_marked_as_worked_out(run):
    _merge(run, "Odd name", "kernels", 1, approach="megakernel")
    e = inflections.inflections(run)["events"][0]
    assert e["approach"] == "megakernel" and e["inferred"] is False
    assert inflections.classify("Split the prompt across GPUs (CP4)", lane="sched") == ("layout", True)


def test_refused_undone_and_live_are_kept_apart(run):
    ledger.append(run, "gate", {"kind": "gate_verdict", "lane": "kernels", "lever": "Bad kernel", "verdict": "rejected", "reason": "slower"})
    ledger.append(run, "loop", {"kind": "integration", "round": 1, "merged": [], "reverted": ["Slow layout CP4"], "verdict": "rejected", "reason": "lost 3%"})
    ledger.append(run, "releases", {"kind": "current", "version": "rel-abc"})
    d = inflections.inflections(run)
    # the three records share a second, so their order within it is not defined
    assert sorted(e["kind"] for e in d["events"]) == ["deployed", "rejected", "rolled_back"] and not any(e["turning"] for e in d["events"])
    assert d["live"]["release"] == "Release rel-abc" and d["counts"]["rejected"] == 1


def test_an_empty_run_has_no_events(run):
    d = inflections.inflections(run)
    assert d["events"] == [] and d["points"] == [] and d["live"] is None


def test_each_measurement_says_official_or_fast(run):
    for tag, conc, kw in (("a", 16, {"mode": "fast"}), ("b", 16, {"mode": "fast", "duration_s": 3612.0}),
                          ("c", 16, {"mode": "fast (1200 s, 1 warmup/lane)"}), ("d", 16, {"mode": "fast"}), ("e", 16, {})):
        ledger.append(run, "points", {"kind": "agentx_point", "tag": tag, "conc": conc, "tput_per_gpu": 1.0, "engine": "resin", **kw})
    ledger.append(run, "points", {"kind": "agentx_point_correction", "tag": "d", "conc": 16, "mode": "official (3600 s, 10 warmup/lane)"})
    ledger.append(run, "points", {"kind": "ref_point", "conc": 16, "engine": "vllm", "tput_per_gpu": 2.0, "mode": "official (3600 s, 10 warmup/lane)"})
    d = inflections.inflections(run)
    assert sorted(str(p["mode"]) for p in d["points"]) == ["None", "fast", "fast", "official", "official"]
    assert d["bars"][16]["mode"] == "official"


def test_a_correction_to_one_load_leaves_the_others_label(run):
    for conc in (1, 16):
        ledger.append(run, "points", {"kind": "agentx_point", "tag": "t", "conc": conc, "tput_per_gpu": 1.0, "mode": "fast", "engine": "resin"})
    ledger.append(run, "points", {"kind": "agentx_point_correction", "tag": "t", "conc": 16, "mode": "official (3600 s, 10 warmup/lane)"})
    assert {p["conc"]: p["mode"] for p in inflections.inflections(run)["points"]} == {1: "fast", 16: "official"}


def test_the_reference_has_one_line_for_each_kind_of_measurement(run):
    for tag, mode, v in (("f", "fast (1200 s, 1 warmup/lane)", 17957.0), ("o", "official (3600 s, 10 warmup/lane)", 26696.0)):
        ledger.append(run, "points", {"kind": "ref_point", "tag": tag, "conc": 16, "engine": "vllm", "tput_per_gpu": v, "mode": mode})
    d = inflections.inflections(run)
    assert {k: b["tput_per_gpu"] for k, b in d["bars_by_kind"][16].items()} == {"fast": 17957.0, "official": 26696.0}
