"""Stage v3's overhead sites from saved profile records (arc/overhead_loop.py, arc/overhead_levers.py,
docs/v3_overheads.md): the site math on Inkling run 2's and DeepSeek B-1's records, the levers each site's evidence allows,
the drill-down with its predictions, the weights from the benchmark's traffic, and the loop end to end with mocked jobs."""
from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from arc import overhead_levers as OL
from arc import overhead_loop as O

ROOT = Path(__file__).resolve().parents[2]
B1 = ROOT / "runs" / "profile-dsv41-h200x4-1203" / "profile" / "B-1"
FIX = Path(__file__).resolve().parent / "fixtures" / "v3"  # Inkling run 2 records, the fields the loop reads (_source)


def saved(sid: str) -> dict:
    return json.loads((FIX / f"inkling_run2_{sid}.json").read_text())


def rec(sid="D4", kind="decode", batch=19, tokens=100_000, step=70.0, busy=48.0, before=20.0, queued=0.5, unmatched=0.0,
        under=1.0, stacks=None, steps=None, calls=None, variant=None, ran=None) -> dict:
    """A record shaped like the profile job's: one timed window, the driver's rank with an idle split."""
    gap = before + queued + unmatched + under
    r0 = {"rank": 0, "kernels": 900, "kernels_per_step": 1500.0, "busy_ms": busy, "gap_ms": gap, "span_ms": busy + gap,
          "largest_gaps_ms": [before], "idle_split": {"min_gap_ms": 0.5, "before_launch_ms_per_step": before,
                                                      "launched_not_started_ms_per_step": queued,
                                                      "not_matched_ms_per_step": unmatched,
                                                      "before_launch_ended_by": [["Memcpy HtoD (Pinned -> Device)", before]]},
          "host_during_idle": {"samples_in_idle": 500, "stacks": stacks if stacks is not None else [
              {"frames": ["resin/engine.py:step", "resin_worker.py:run"], "share_of_idle_samples": 0.9}]},
          "host_calls_per_step": calls or {"cudaGraphLaunch": [1.0, 2.5], "cudaEventSynchronize": [1.0, 47.0],
                                           "cudaStreamSynchronize": [1.0, 0.01], "cudaDeviceSynchronize": [0.075, 0.01]}}
    sc = {"id": sid, "kind": kind, "batch": batch, "prompt_tokens": tokens, **({"variant": variant} if variant else {})}
    return {"scenario": sc, "batch_on_this_replica": {"asked": batch, "ran": ran or batch},
            "windows": [{"k": 0, "what": kind, "step_ms": steps or [step] * 10, "recorded": {"ranks": [r0]}}]}


# ---- the sites of a window ------------------------------------------------------------------------------------------
def test_a_window_splits_its_idle_into_sites_that_add_up_to_the_idle_and_syncs_are_evidence_not_a_site():
    found = {s["kind"]: s for s in O.sites([rec()])}
    assert set(found) == {"H1", "H2", "H6"}  # no sync site: a sync is the host waiting while the GPU works
    assert found["H1"]["lost_ms"] == 20.0 and found["H2"]["lost_ms"] == 0.5 and found["H6"]["lost_ms"] == 1.0
    assert sum(s["lost_ms"] for s in found.values()) == pytest.approx(found["H1"]["gap_ms"])
    ev = found["H1"]["evidence"]
    assert ev["syncs_per_step"] == 2.0 and "cudaDeviceSynchronize" not in ev["syncs"]  # the driver's own, at window edges
    assert ev["ended_by"][0][0].startswith("Memcpy HtoD") and ev["stacks"][0]["frames"][0] == "resin/engine.py:step"
    assert found["H1"]["regime"] == "decode/19/100000"


def test_one_off_long_steps_are_their_own_site_and_leave_the_typical_steps_idle():
    r = rec(sid="D1", batch=1, tokens=512, step=8.8, busy=8.3, before=3.6, queued=0.0, under=0.3,
            steps=[8.8] * 39 + [152.8])
    found = {s["kind"]: s for s in O.sites([r])}
    assert found["H5"]["lost_ms"] == pytest.approx(3.6) and "H1" not in found  # the one long gap was the whole H1
    assert found["H5"]["step_ms"] == 8.8 and found["H5"]["mean_step_ms"] == pytest.approx(12.4)


def test_eager_steps_are_launch_bound_sites():
    r = rec(kind="prefill", batch=1, tokens=512, calls={"cudaLaunchKernel": [900.0, 4.5]})
    found = {s["kind"]: s for s in O.sites([r])}
    assert found["H3"]["lost_ms"] == 4.5 and found["H3"]["evidence"]["launches_per_step"] == 900.0
    assert O.levers(found["H3"]) == ["L1", "L2"]


def test_inkling_d4_run_2_its_idle_matched_no_call_so_it_must_be_measured_again_before_any_lever():
    found = O.sites([saved("D4")])
    by = {s["kind"]: s for s in found}
    assert by["H0"]["lost_ms"] == 17.83 and by["H2"]["lost_ms"] == 0.014 and by["H6"]["lost_ms"] == 1.718
    assert sum(s["lost_ms"] for s in found) == pytest.approx(19.562) and by["H0"]["batch"] == 19  # 19 of 32 fit
    assert by["H0"]["step_ms"] == 68.457 and O.levers(by["H0"]) == []
    assert "not measured" in O.needs_drill(by["H0"], found)
    plan = O.drill_plan(by["H0"], "x")
    assert plan["params"] == {"job": "A", "only": ["D4"], "host_sampling": True, "shapes": {"D4": [
        {"batch": 19, "prompt_tokens": 100_000}, {"batch": 9, "prompt_tokens": 100_000}, {"batch": 19, "prompt_tokens": 50_000}]}}
    assert [p["shape"] for p in plan["predictions"]] == ["D4@b19", "D4@b9", "D4@b19p50000"]
    assert plan["predictions"][0]["expect"]["idle_ms"] == [14.672, 24.453]


def test_inkling_d1_run_2_the_one_long_step_is_h5_and_m1_p1_have_host_work_with_two_syncs_per_step():
    d1 = {s["kind"]: s for s in O.sites([saved("D1")])}
    assert d1["H5"]["lost_ms"] == 3.6 and d1["H5"]["evidence"]["one_off_steps_ms"] == [152.804] and "H1" not in d1
    m1 = {s["kind"]: s for s in O.sites([saved("M1")])}
    assert m1["H1"]["lost_ms"] == 24.905 and m1["H1"]["regime"] == "mixed/4/100000"
    assert O.levers(m1["H1"]) == ["L5", "L3"]  # 2.08 syncs per step; no sampled stacks, so no L6 yet
    assert "no sampled stacks" in O.needs_drill(m1["H1"], [m1["H1"]])
    p1 = {s["kind"]: s for s in O.sites([saved("P1")])}
    assert p1["H1"]["lost_ms"] == 0.969 and p1["H6"]["lost_ms"] == 2.093


@pytest.mark.skipif(not (B1 / "D1.json").exists(), reason="job B-1's records are not in this checkout")
def test_saved_deepseek_records_without_an_idle_split_say_the_kind_is_not_measured():
    found = O.sites(O.load(B1))
    d1 = [s for s in found if s["scenario"] == "D1"]
    assert d1 and d1[0]["kind"] == "H0" and d1[0]["lost_ms"] == pytest.approx(0.549, abs=0.01)
    assert "no idle split" in d1[0]["evidence"]["why"] and d1[0]["tag"] == "B-1"


# ---- which records, which weights -----------------------------------------------------------------------------------
def test_records_newest_per_scenario_a_drill_at_the_shape_that_ran_supersedes_tools_and_gates_left_out(tmp_path):
    import os
    import time

    def put(tag, r, age):
        d = tmp_path / "profile" / tag
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{r['scenario']['id']}.json"
        p.write_text(json.dumps(r))
        os.utime(p, (time.time() - age, time.time() - age))

    put("A", rec(ran=19, batch=32), 300)
    put("A", rec(sid="D1", batch=1, tokens=512), 300)
    put("D-nsys", {**rec(sid="D1", batch=1, tokens=512), "tool": "nsys"}, 100)  # the tool's timing: left out
    put("oloop-drill-1", rec(sid="D4@b19", batch=19, before=21.0), 50)
    put("oloop-drill-1", rec(sid="D4@b9", batch=9, before=10.0), 50)
    put("oloop-gate-1", rec(sid="D1", batch=1, tokens=512, before=0.0), 10)  # a lane's commit, not the engine
    got = {r["scenario"]["id"]: r for r in O.records_of(tmp_path)}
    assert set(got) == {"D1", "D4", "D4@b9"} and got["D1"]["_tag"] == "A"
    assert got["D4"]["_tag"] == "oloop-drill-1" and got["D4"]["scenario"]["measured_as"] == "D4@b19"
    found = O.sites(list(got.values()))
    d4 = next(s for s in found if s["scenario"] == "D4" and s["kind"] == "H1")
    assert O.scaling(found, d4)["half_users"]["ratio"] == pytest.approx(10.0 / 21.0, abs=1e-3)


def test_sites_rank_by_seconds_lost_per_hour_of_the_benchmarks_traffic_at_16_users():
    small = rec(sid="D3-16", batch=16, tokens=512, step=18.0, busy=16.0, before=1.8, queued=0.0, under=0.2)
    found = [s for s in O.sites([rec(), small]) if s["kind"] == "H1"]
    unweighted = O.rank(found)
    assert unweighted[0]["scenario"] == "D4" and "not weighted" in unweighted[0]["weighted_by"]
    # the benchmark at 16 users: mostly decode at 16 users with short histories, a little at long ones
    sw = O.scenario_weights(found, {"decode/16/600": 0.85, "decode/16/90000": 0.05, "prefill/1/4000": 0.1})
    assert sw["D3-16"]["share"] == pytest.approx(0.85) and sw["D4"]["share"] == pytest.approx(0.05)
    w = O.rank(found, {k: v["share"] for k, v in sw.items()}, "the benchmark lane's accounting")
    assert [s["scenario"] for s in w] == ["D3-16", "D4"] and w[0]["weighted_by"] == "the benchmark lane's accounting"
    assert w[0]["seconds_lost_per_hour"] == pytest.approx(0.85 * 3600 * 1.8 / 18.0, abs=0.01)
    assert w[1]["seconds_lost_per_hour"] == pytest.approx(0.05 * 3600 * 20.0 / 70.0, abs=0.01)


def test_the_loop_reads_the_benchmark_runs_traffic_shares_when_it_has_none(tmp_path, monkeypatch):
    from arc import ledger
    monkeypatch.setattr(ledger, "read", lambda rid, stream: [{"kind": "traffic_shares", "source": "runs/b/acct.json",
                                                             "shares": {"decode/16/600": 0.9, "prefill/1/4000": 0.1}}]
                        if (rid, stream) == ("fixedbench-x", "accounting") else [])
    o = Orch(tmp_path, {})
    found = O.sites([rec(sid="D3-16", batch=16, tokens=512), rec()])
    assert O.OverheadLoop(o).weights(found) == ({}, None)
    o.spec.overhead_loop.traffic_run = "fixedbench-x"
    w, basis = O.OverheadLoop(o).weights(found)
    assert w == {"D3-16": 0.9, "D4": 0.0} and "runs/b/acct.json" in basis


def test_a_shape_is_a_measurement_of_its_regime_a_variant_is_not_traffic_and_the_workload_regime_is_the_fallback():
    found = O.sites([rec(), rec(sid="D4@b9", batch=9), rec(sid="D3-16", batch=16, tokens=512),
                     rec(sid="P1", kind="prefill", batch=1, tokens=512), rec(sid="D4@b19@off", batch=19, variant="off")])
    sw = O.scenario_weights(found, {"decode/16/512": 0.7, "decode/8/90000": 0.1, "prefill/1/512": 0.2})
    assert "D4@b19@off" not in sw and sw["D4@b9"]["share"] == 0.1 and sw["D4"]["share"] == 0.0
    assert sw["D3-16"]["share"] == 0.7 and sw["P1"]["share"] == 0.2
    shares = O.shares_from_workload_regime({"shares": {"16": 0.25}, "prefill_share": 0.25}, found)
    assert shares == {"decode/16/512": 0.75, "prefill/1/512": 0.25}


def test_the_benchmarks_regimes_no_scenario_is_near_are_planned_largest_first_with_predictions():
    # DeepSeek c16's traffic (the bench lane's record, the five largest keys) against B-1's scenarios
    found = O.sites([rec(sid="D2", batch=1, tokens=100_000), rec(sid="D4", batch=32, tokens=100_000),
                     rec(sid="D3", batch=32, tokens=512)])
    record = {"shares": {"decode/6/169690": 0.153, "mixed/6/75719": 0.086, "decode/6/108854": 0.085,
                         "decode/32/100000": 0.05, "prefill/1/5000": 0.0025},
              "evidence": {"decode/6/169690": {"mean_step_ms": 26.98}, "mixed/6/75719": {"mean_step_ms": 73.24}}}
    gaps = O.coverage(found, record)
    assert [g["key"] for g in gaps] == ["decode/6/169690", "mixed/6/75719", "decode/6/108854"]  # 32x100k is measured
    assert gaps[1]["distance"] is None  # no mixed scenario at all
    plan = O.cover_plan(gaps, 100_000)
    assert plan["scenario"] == "D4" and plan["keys"] == ["decode/6/169690", "decode/6/108854"]
    assert plan["params"]["shapes"] == {"D4": [{"batch": 6, "prompt_tokens": 169690}, {"batch": 6, "prompt_tokens": 108854}]}
    assert [p["shape"] for p in plan["predictions"]] == ["D4@b6p169690", "D4@b6p108854"]
    assert plan["predictions"][0]["expect"]["step_ms"] == [20.235, 33.725] and plan["predictions"][1]["expect"]["step_ms"] is None
    got = [rec(sid="D4@b6p169690", batch=6, tokens=169690, step=27.5, busy=26.5, before=0.6, queued=0.1, under=0.2),
           rec(sid="D4@b6p108854", batch=6, tokens=108854, step=20.0, busy=17.0, before=2.5, queued=0.1, under=0.3)]
    v = O.cover_verdict(plan, got)
    assert [x["verdict"] for x in v] == ["inside", "wrong"]  # the second: idle 2.9 of a 20 ms step, 14.5%
    assert O.cover_plan(gaps[1:2], 100_000)["params"]["shapes"] == {"M1": [{"batch": 6, "prompt_tokens": 75719}]}


def test_the_loop_measures_the_uncovered_traffic_first_then_ranks_with_it(tmp_path, monkeypatch):
    from arc import ledger
    record = {"kind": "traffic_shares", "source": "runs/b/acct.json", "shares": {"decode/6/169690": 0.6, "decode/32/100000": 0.4},
              "evidence": {"decode/6/169690": {"mean_step_ms": 27.0}}}
    monkeypatch.setattr(ledger, "read", lambda rid, stream: [record] if (rid, stream) == ("fixedbench-x", "accounting") else [])
    _write(tmp_path, "B-1", [rec(sid="D4", batch=32, tokens=100_000, step=61.0, busy=59.0, before=1.0, queued=0.1, under=0.3)])
    shaped = [rec(sid="D4@b6p169690", batch=6, tokens=169690, step=27.0, busy=25.6, before=0.8, queued=0.1, under=0.3)]
    o = Orch(tmp_path, {"oloop-cover-1": shaped}, profile_job={"context": 1_048_576, "max_batch": 32, "setting": "frozen-1203"})
    o.spec.overhead_loop.traffic_run, o.spec.overhead_loop.cover_min_share = "fixedbench-x", 0.02
    loop = O.OverheadLoop(o)
    loop.turn()
    name, params, tag, before_job = o.jobs[0]
    assert tag == "oloop-cover-1" and "cover_planned" in before_job and params["prompts"] == "agentx"
    assert params["shapes"] == {"D4": [{"batch": 6, "prompt_tokens": 169690}]} and params["setting"] == "frozen-1203"
    res = next(r for r in o.read("oloop") if r["kind"] == "cover_result")
    assert res["results"][0]["verdict"] == "inside"
    sites_rec = [r for r in o.read("oloop") if r["kind"] == "sites"][-1]
    top = sites_rec["sites"][0]
    assert top["scenario"] == "D4@b6p169690" and top["share_of_traffic"] == 0.6  # weighted by the regime it measured
    loop.turn()
    assert len([j for j in o.jobs if j[2].startswith("oloop-cover")]) == 1  # each regime once


# ---- levers, scaling, the drill-down's verdict ----------------------------------------------------------------------
def test_l4_needs_a_drill_down_that_shows_the_host_work_growing_with_the_tokens_held():
    h1 = next(s for s in O.sites([rec()]) if s["kind"] == "H1")
    assert O.levers(h1) == ["L5", "L3", "L6"]  # 2 syncs per step; Python frames in 90% of the idle samples
    assert O.levers(h1, {"half_tokens": {"ratio": 0.52}})[0] == "L4"
    assert "L4" not in O.levers(h1, {"half_tokens": {"ratio": 0.98}, "half_users": {"ratio": 0.5}})  # tokens decide
    held, why = OL.grows_with_held({"half_users": {"ratio": 0.53}})
    assert held and "not told apart" in why
    assert OL.grows_with_held({}) == (None, "no drill-down at half the users or half the tokens yet")


def drill_records(full_before=21.0, half_users=10.0, half_tokens=11.0, queued=0.5):
    return O.sites([rec(sid="D4@b19", batch=19, before=full_before, queued=queued),
                    rec(sid="D4@b9", batch=9, before=half_users), rec(sid="D4@b19p50000", batch=19, tokens=50_000,
                                                                       before=half_tokens)])


def test_the_drill_down_verdicts_my_d4_prediction_holds_or_the_tokens_held_do_not_matter():
    d4 = next(s for s in O.sites([saved("D4")]) if s["kind"] == "H0")
    plan = O.drill_plan(d4, "x")
    held = O.drill_verdict(plan, drill_records())
    assert [r["verdict"] for r in held["results"]] == ["inside", "inside", "inside"]
    assert held["results"][2]["measured"]["ratio"] == pytest.approx(11.0 / 21.0, abs=1e-3)
    flat = O.drill_verdict(plan, drill_records(half_tokens=20.0))  # Inkling run 3's hypothesis: 0.75-1.25
    assert flat["results"][2]["verdict"] == "wrong" and flat["results"][1]["verdict"] == "inside"
    waiting = O.drill_verdict(plan, drill_records(full_before=4.0, queued=17.0))  # the idle is waiting, not host work
    assert waiting["results"][0]["verdict"] == "wrong" and waiting["results"][0]["measured"]["before_share"] < 0.8
    assert O.drill_verdict(plan, [])["results"][0]["verdict"] == "not measured"
    ten = O.sites([rec(sid="D4@b19", batch=19, before=21.0), rec(sid="D4@b10", batch=10, before=11.0)])  # run 3's shapes
    v = O.drill_verdict(plan, ten)["results"]
    assert v[1]["verdict"] == "inside" and v[1]["measured"]["scenario"] == "D4@b10" and v[2]["verdict"] == "not measured"


def test_a_brief_carries_its_evidence_flag_gate_and_the_prediction_it_must_write():
    h1 = O.rank([s for s in O.sites([rec()]) if s["kind"] == "H1"])[0]
    b = O.brief(h1, "L4", "why", {"half_tokens": {"ratio": 0.52}})
    assert b["flag"] == "ARC_V3_L4_D4" and len(b["gate"]) == 4 and "run time" in b["flag_rule"]
    assert b["prediction"]["if_all_removed_step_ms"] == pytest.approx(50.0) and "proves it wrong" in b["prediction_required"]


def test_the_sites_own_gate():
    before = {"kind": "H1", "scenario": "D4", "lost_ms": 21.9, "step_ms": 71.7}
    after = {**before, "lost_ms": 3.0, "step_ms": 52.0}
    assert O.verdict(before, after, [], [], 0.5)["pass"]
    v = O.verdict(before, {**after, "lost_ms": 15.0}, [], [], 0.5)
    assert not v["pass"] and "needs at most half" in v["why"]
    other_b, other_a = [{"kind": "H2", "scenario": "D4", "lost_ms": 0.4}], [{"kind": "H2", "scenario": "D4", "lost_ms": 2.0}]
    v = O.verdict(before, after, other_b, other_a, 0.5)
    assert not v["pass"] and v["others_worse"] == [("H2", "D4", 2.0)]


# ---- the loop, end to end with mocked jobs ----------------------------------------------------------------------------
class Orch:
    """The orchestrator's surface the loop uses: ledger streams, lever states, jobs (mocked: each profile job writes the
    records `results[tag]` into runs/<rid>/profile/<tag>/ as the real one does)."""

    def __init__(self, d: Path, results: dict, profile_job=None):
        self.dir, self.rid, self.sparse, self.results = d, "r-test", True, results
        self.streams: dict[str, list] = {}
        self.jobs: list = []

        class Lanes:
            def enabled(self, lane):
                return lane in ("runtime", "step")
        self.spec = types.SimpleNamespace(lanes=Lanes(), overhead_loop=types.SimpleNamespace(
            enabled=True, min_lost_s_per_h=10.0, max_sites=6, profile_job=profile_job, profile_run=None,
            traffic_run=None, cover_min_share=0.02))

    def read(self, stream):
        return list(self.streams.get(stream, []))

    def rec(self, stream, kind, **kw):
        self.streams.setdefault(stream, []).append({"kind": kind, **kw})

    def lever_states(self):
        out: dict = {}
        for r in self.read("levers"):
            out.setdefault(r["lever"], {}).update({k: v for k, v in r.items() if k != "kind"})
        return out

    def integration(self):
        return self.dir / "wt" / "integration", f"run/{self.rid}/integration"

    def set_lever(self, lever, status, **kw):
        self.rec("levers", "lever_status", lever=lever, status=status, **kw)

    def job(self, name, params, tag):
        self.jobs.append((name, params, tag, [k for k, _ in ((r["kind"], 0) for r in self.read("oloop"))]))
        d = self.dir / "profile" / tag
        d.mkdir(parents=True, exist_ok=True)
        for r in self.results.get(tag) or []:
            (d / f"{r['scenario']['id']}.json").write_text(json.dumps(r))
        return {"tag": tag} if self.results.get(tag) else {"error": "the engine did not start"}


def _write(d: Path, tag: str, records: list[dict]) -> None:
    (d / "profile" / tag).mkdir(parents=True, exist_ok=True)
    for r in records:
        (d / "profile" / tag / f"{r['scenario']['id']}.json").write_text(json.dumps(r))


def test_the_loop_drills_first_proposes_from_the_drill_gates_each_lever_on_its_site_and_closes_the_gap(tmp_path, monkeypatch):
    from arc import agents

    monkeypatch.setattr(agents, "worktree", lambda rid, name, base, sparse=False: (tmp_path / "wt" / name, f"run/{rid}/{name}"))
    _write(tmp_path, "A", [saved("D4")])  # Inkling run 2: D4's idle matched no call
    drill = [rec(sid="D4@b19", batch=19, before=19.0), rec(sid="D4@b9", batch=9, before=9.5),
             rec(sid="D4@b19p50000", batch=19, tokens=50_000, before=10.0)]
    # the change is on by default; the variant sets its flag to 0
    good = [rec(sid="D4@b19", batch=19, before=2.0, step=53.0), rec(sid="D4@b19@off", batch=19, before=19.0, variant="off")]
    bad = [rec(sid="D4@b19", batch=19, before=17.0, step=69.0), rec(sid="D4@b19@off", batch=19, before=19.0, variant="off")]
    after = [rec(sid="D4@b19", batch=19, before=2.5, step=53.5)]  # the integrated engine, measured again
    o = Orch(tmp_path, {"oloop-drill-1": drill, "oloop-gate-1": good, "oloop-gate-2": bad, "oloop-after-1": after},
             profile_job={"context": 1_048_576, "max_batch": 32, "setting": "release", "steps": 40})
    loop = O.OverheadLoop(o)

    added = loop.turn()
    kinds = [r["kind"] for r in o.read("oloop")]
    assert kinds[:3] == ["drill_planned", "drill_result", "task"]
    name, params, tag, before_job = o.jobs[0]
    assert (name, tag) == ("profile", "oloop-drill-1") and "drill_planned" in before_job  # predicted before it ran
    assert params["job"] == "A" and params["setting"] == "release" and params["host_sampling"]
    res = next(r for r in o.read("oloop") if r["kind"] == "drill_result")
    assert [x["verdict"] for x in res["results"]] == ["inside", "inside", "inside"]
    tasks = [r["brief"] for r in o.read("oloop") if r["kind"] == "task"]
    assert added == len(tasks) and [t["lever"] for t in tasks if t["site"]["kind"] == "H1"][:3] == ["L4", "L5", "L3"]
    l4 = next(t for t in tasks if t["lever"] == "L4")
    assert l4["site"]["scenario"] == "D4" and l4["scaling"]["half_tokens"]["ratio"] == pytest.approx(10.0 / 19.0, abs=1e-3)
    props = [r for r in o.read("levers") if r["kind"] == "lever_proposed"]
    assert all(p["source"] == "overhead-loop" for p in props) and {p["lane"] for p in props} <= {"runtime", "step"}
    assert loop.turn() == 0 and len(o.jobs) == 1  # nothing proposed or drilled twice
    _write(tmp_path, "oloop-drill-1", [rec(sid="D4@b19", batch=19, before=18.0)])  # new numbers, the same site
    assert loop.turn() == 0  # a task per (scenario, site kind, lever), whatever its numbers

    lv4 = next(p["lever"] for p in props if p["lever"].startswith(OL.text("L4")))
    lv5 = next(p["lever"] for p in props if p["lever"].startswith(OL.text("L5")))
    other = {"lever": "a kernel lane's lever", "verdict": "confirmed", "commit": "c0"}
    out = loop.gate([{"lever": lv4, "commit": "c4", "agent": "a4"}, {"lever": lv5, "commit": "c5", "agent": "a5"}, other])
    assert [v["lever"] for v in out] == [lv4, "a kernel lane's lever"]
    gates = [r for r in o.read("oloop") if r["kind"] == "gate"]
    assert gates[0]["pass"] and gates[0]["lost_after_ms"] == 2.0 and gates[0]["step_after_ms"] == 53.0
    assert not gates[1]["pass"] and "needs at most half" in gates[1]["why"]
    g_params = o.jobs[1][1]
    assert g_params["variants"] == [{"suffix": "off", "env": {"ARC_V3_L4_D4": "0"}}] and g_params["only"] == ["D4"]
    assert g_params["shapes"] == {"D4": [{"batch": 19, "prompt_tokens": 100_000}]} and g_params["resin_src"].endswith("oloop-gate-1")
    assert o.lever_states()[lv5]["status"] == "failed" and "site's own gate" in o.lever_states()[lv5]["evidence"]
    assert loop.gate([{"lever": lv4, "commit": "c4"}]) == [{"lever": lv4, "commit": "c4"}] and len(o.jobs) == 3  # once per commit

    o.set_lever(lv4, "merged")  # integrated: the loop measures the integrated engine's site again, then closes it
    loop.turn()
    name, params, tag, before_job = o.jobs[3]
    assert tag == "oloop-after-1" and "remeasure_planned" in before_job and params["resin_src"].endswith("integration")
    res = next(r for r in o.read("oloop") if r["kind"] == "remeasure_result")
    assert res["lost_ms"] == 2.5 and res["verdict"] == "inside" and res["levers"] == [lv4]
    closed = [r for r in o.read("oloop") if r["kind"] == "gap_closed"]
    assert len(closed) == 1 and closed[0]["lost_before_ms"] == 19.0 and closed[0]["lost_now_ms"] == 2.5
    loop.turn()
    assert len(o.jobs) == 4 and len([r for r in o.read("oloop") if r["kind"] == "gap_closed"]) == 1  # once


def test_without_a_profile_job_the_loop_records_the_drill_down_as_needed_and_the_failed_job_as_not_measured(tmp_path):
    _write(tmp_path, "A", [saved("D4")])
    o = Orch(tmp_path, {})
    O.OverheadLoop(o).turn()
    assert [r["kind"] for r in o.read("oloop")][0] == "drill_needed" and not o.jobs
    o2 = Orch(tmp_path, {}, profile_job={"context": 1_048_576, "max_batch": 32})
    O.OverheadLoop(o2).turn()
    res = next(r for r in o2.read("oloop") if r["kind"] == "drill_result")
    assert res["error"] == "the engine did not start" and "failed" in res["summary"]
    off = Orch(tmp_path, {})
    off.spec.overhead_loop.enabled = False
    assert O.OverheadLoop(off).turn() == 0 and off.read("oloop") == [] and O.OverheadLoop(off).gate([{"x": 1}]) == [{"x": 1}]


def test_stage_v3_runs_the_overhead_loop_with_a_lane_that_takes_its_levers():
    from arc.spec import V3_PHASES, RunSpec

    base = {"model": "thinkingmachines/Inkling-2-Mini", "stage": "v3"}
    with pytest.raises(ValueError, match="overhead_loop.enabled"):
        RunSpec.model_validate(base)
    with pytest.raises(ValueError, match="runtime and step lanes"):
        RunSpec.model_validate({**base, "overhead_loop": {"enabled": True}, "lanes": {"runtime": False, "step": False}})
    with pytest.raises(ValueError, match="profile_run"):  # v3 has no profile phase: it follows a v1 run
        RunSpec.model_validate({**base, "overhead_loop": {"enabled": True}})
    s = RunSpec.model_validate({**base, "overhead_loop": {"enabled": True, "profile_run": "inkling-2-mini-h200x1-1203-151156"}})
    assert s.stage == "v3" and "loop" in V3_PHASES and "winner" not in V3_PHASES and "reference" in V3_PHASES
    assert RunSpec.model_validate({"model": "thinkingmachines/Inkling-2-Mini"}).stage == "full"


def test_inkling_d4_run_3_the_host_work_is_before_the_launch_and_switches_on_past_a_size():
    """Inkling run 3's drill-down (profile/D4-drill, host sampled, the recorder with copy calls): at 19 users x 100k the
    idle is host work before the next step's input copy; at 10 x 100k and at 19 x 50k it is gone. The prediction in
    docs/v3_overheads.md section 8 (it grows in proportion with the tokens held) is wrong on both half shapes."""
    recs = [json.loads((FIX / f"inkling_run3_{n}.json").read_text()) for n in ("D4_b19", "D4_b10", "D4_b19p50000")]
    found = O.sites(recs)
    full = next(s for s in found if s["scenario"] == "D4@b19" and s["kind"] == "H1")
    assert full["lost_ms"] == 16.502 and full["gap_ms"] == 18.435 and full["step_ms"] == 70.165
    assert full["evidence"]["ended_by"] == [["Memcpy HtoD (Pinned -> Device)", 16.502]]
    assert full["evidence"]["stacks"][0]["frames"][0] == "resin/backend/cuda/staging.py:host"
    sc = O.scaling(found, full)
    assert sc["half_users"]["ratio"] == 0.0 and sc["half_users"]["batch"] == 10 and sc["half_users"]["step_ms"] == 29.878
    assert sc["half_tokens"]["ratio"] == 0.0 and sc["half_tokens"]["prompt_tokens"] == 50000
    lv = OL.applicable(full, sc)
    assert [x for x, _ in lv] == ["L4", "L5", "L3", "L6"] and lv[0][1].startswith("a threshold")
    plan = O.drill_plan({**full, "scenario": "D4", "kind": "H0", "gap_ms": 19.562}, "run 2's idle matched no call")
    v = {r["shape"]: r for r in O.drill_verdict(plan, found)["results"]}
    assert v["D4@b19"]["verdict"] == "inside" and v["D4@b19"]["measured"]["before_share"] == pytest.approx(0.895, abs=1e-3)
    assert v["D4@b9"]["verdict"] == "wrong" and v["D4@b9"]["measured"]["scenario"] == "D4@b10"  # 10 of 19 users
    assert v["D4@b19p50000"]["verdict"] == "wrong" and v["D4@b19p50000"]["measured"]["ratio"] == 0.0
