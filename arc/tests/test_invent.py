"""The lever-invention step in the app (arc/invent.py, docs/lever_invention.md section 3): triggers computed from the
records as the replays framed them, the rate rule, the background step with its checks, the queue, and outcomes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arc import invent, ledger, sched_loop

import os
CANON = Path(os.environ.get("ARC_CANON_REPO") or Path(__file__).resolve().parents[2])
BENCH = CANON / "runs" / "bench-1203"
SMOKE_REF = BENCH / "speed-inkling-vllm-c16-1203-033248" / "c16__aiperf_artifacts__profile_export.jsonl"
INKLING = "thinkingmachines/Inkling-2-Mini"
FIXED = "fixedbench-inkling-2-mini-h200x1-1203"


class Led:
    def __init__(self):
        self.s: dict[str, list] = {}

    def record(self, stream, rec):
        self.s.setdefault(stream, []).append({"t": "2026-12-04T03:00:00-0800", **rec})
        return f"sha{len(self.s[stream])}"

    def read(self, stream):
        return list(self.s.get(stream, []))


def _req(conv, turn, ttft_ms, prompt=1000, cached=None, out=10, start=0, end=1, itl_ms=50.0, phase="profiling"):
    m = {"time_to_first_token": {"value": ttft_ms}, "inter_token_latency": {"value": itl_ms},
         "usage_prompt_tokens": {"value": prompt}, "output_sequence_length": {"value": out}}
    if cached is not None:
        m["usage_prompt_cache_read_tokens"] = {"value": cached}
    return {"metadata": {"benchmark_phase": phase, "conversation_id": conv, "turn_index": turn,
                         "request_start_ns": int(start * 1e9), "request_end_ns": int(end * 1e9)}, "metrics": m}


def _write(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


# ---- computed as the replays framed them -------------------------------------------------------------------------
@pytest.mark.skipif(not SMOKE_REF.exists(), reason="the 600 s smoke records are not on this machine")
def test_case1_numbers_are_the_replay_framing():
    """Replay case 1's trigger, rebuilt by the code: matched requests, same-window tokens, the two outliers; the scored
    p90 TTFT and throughput gaps are censored (they do not fire T1)."""
    v = invent.requests(SMOKE_REF)
    o = invent.requests(BENCH / "speed-inkling-ours-c16-1203-075235" / "c16__aiperf_artifacts__profile_export.jsonl")
    m = invent.matched(o, v, 600, (1, 1))
    assert m["matched"] == 42 and m["finished"] == {"ours": 45, "ref": 42}
    assert (round(m["p90_ttft"]["ours"], 2), round(m["p90_ttft"]["ref"], 2)) == (27.71, 28.17)
    assert m["p50_ttft"]["ours"] == pytest.approx(2.37, abs=0.006) and round(m["p50_ttft"]["ref"], 2) == 0.66
    assert (round(m["same_window_tok_s_gpu"]["ours"]), round(m["same_window_tok_s_gpu"]["ref"])) == (9591, 8684)
    assert [(x["conversation"][:8], x["turn"], x["cached_ours"]) for x in m["outliers"]] == [("0196085d", 84, 0),
                                                                                            ("07dd4053", 43, 0)]
    assert not m["ref_reports_cached"]
    rows = {r["metric"]: r for r in invent.t1({"tput_per_gpu": 10359, "p90_ttft": 63.6}, {"tput_per_gpu": 11534,
                                                                                         "p90_ttft": 28.2}, m, {})["rows"]}
    assert rows["tput_per_gpu"]["censored"] and rows["p90_ttft"]["censored"]


@pytest.mark.skipif(not SMOKE_REF.exists(), reason="the 600 s smoke records are not on this machine")
def test_case2a_numbers_are_the_replay_framing():
    v = invent.requests(SMOKE_REF)
    o = invent.requests(BENCH / "speed-inkling-ours-c16-1203-043047" / "c16__aiperf_artifacts__profile_export.jsonl")
    m = invent.matched(o, v, 600, (1, 1))
    assert m["matched"] == 21 and round(m["same_window_tok_s_gpu"]["ours"]) == 3976
    assert (round(m["p90_ttft"]["ours"], 1), round(m["p90_ttft"]["ref"], 2)) == (167.6, 8.28)
    assert sorted((x["conversation"][:8], x["turn"]) for x in m["outliers"]) == [
        ("04dba6fe", 4), ("07dd4053", 43), ("07dd4053", 56), ("085411a4", 0)]
    t = invent.t1({"tput_per_gpu": 5055, "p90_ttft": 167.6}, {"tput_per_gpu": 11534, "p90_ttft": 28.2}, m, {})
    assert {r["metric"] for r in t["fire"]} == {"tput_per_gpu", "p90_ttft"}


def test_t1_counts_only_per_metric_predictions_of_open_levers():
    ours, ref = {"tput_per_gpu": 5000.0}, {"tput_per_gpu": 10000.0}  # the reference leads by 100%
    plain = {"a": {"status": "proposed", "est_gain_pct": 50}}  # a ranking weight, not a prediction
    assert invent.t1(ours, ref, None, plain)["rows"][0]["explained_share"] == 0.0
    pred = {"a": {"status": "proposed", "predicted": {"tput_per_gpu": [60, 80]}},  # closes 0.7 of the lead
            "b": {"status": "rejected", "predicted": {"tput_per_gpu": [100, 100]}}}  # not open: not counted
    r = invent.t1(ours, ref, None, pred)
    assert r["rows"][0]["explained_share"] == 0.7 and r["fire"] == []  # 30% unexplained is not over 30%
    two = {"a": {"status": "testing", "predicted": {"tput_per_gpu": [40, 40]}},
           "b": {"status": "staffed", "predicted": {"tput_per_gpu": [40, 40]}}}
    assert invent.t1(ours, ref, None, two)["rows"][0]["explained_share"] == 0.64  # 1 - 0.6 * 0.6, not 0.8


def test_t1_ignores_a_gap_below_noise():
    assert invent.t1({"tput_per_gpu": 9500.0}, {"tput_per_gpu": 10000.0}, None, {})["fire"] == []


def _diag(o_hit=0.2, r_hit=0.2, o_acc=2.3, r_acc=3.0):
    side = lambda h, a: {"cache_hit_rate": h, "acceptance_length": a, "pool": {"tokens": 2_000_000},  # noqa: E731
                         "records": "not measured"}
    return {"sides": {"ours": side(o_hit, o_acc), "ref": side(r_hit, r_acc)}}


def test_t2_a_counter_an_open_lever_targets_does_not_fire():
    open_ = {"draft verification: rejection sampling at temperature > 0": {"status": "proposed"}}
    b = invent.t2(_diag(), None, open_)
    assert [r["counter"] for r in b["fire"]] == []  # acceptance differs 23%, the rule lever targets it
    b = invent.t2(_diag(), None, {})
    assert [r["counter"] for r in b["fire"]] == ["acceptance_length"]


def test_t2_zero_against_nonzero_and_outliers_fire():
    b = invent.t2(_diag(o_hit=0.0, r_hit=0.05, o_acc=3.0), {"outliers": [{"conversation": "c", "turn": 1}]}, {})
    assert {r["counter"] for r in b["fire"]} == {"cache_hit_rate", "ttft_outliers"}
    assert next(r for r in b["rows"] if r["counter"] == "cache_hit_rate")["zero_vs_nonzero"]


def test_t3_fires_when_the_target_moved_and_the_gain_did_not():
    led = Led()
    led.record("levers", {"kind": "lever_proposed", "lever": "L", "lane": "sched", "evidence": "first",
                          "targets": {"cache_hit_rate": "up"}, "status": "proposed"})
    led.record("levers", {"kind": "lever_status", "lever": "L", "status": "rejected", "outcome": {
        "verdict": "rejected", "why": "throughput -4.7%", "load_done_at": "T",
        "against": {"tput_per_gpu": 4889.6, "cache_hit_rate": 0.2084, "setting": "release"},
        "measured": {"tput_per_gpu": 4659.3, "cache_hit_rate": 0.3428}, "delta_pct": {"tput_per_gpu": -4.7}}})
    got = invent.t3("T", invent.lever_states(led.read), led.read, INKLING, 16)
    assert len(got) == 1 and got[0]["target_moved"][0]["change_pct"] == 64.5 and got[0]["proposed_evidence"] == "first"
    assert invent.t3("other load", invent.lever_states(led.read), led.read, INKLING, 16) == []


def test_t4_config_diff_against_the_reference():
    args = ["--max-num-seqs", "32", "--gpu-memory-utilization", "0.90", "--speculative-config",
            '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}']
    cfg = {"max_batch": 32, "gmu": 0.9, "draft_tokens": 7}
    b = invent.t4(args, cfg, {})
    assert [r["feature"] for r in b["fire"]] == ["draft_sample_method"]
    covered = invent.t4(args, cfg, {"draft verification: rejection sampling at temperature > 0": {"status": "proposed"}})
    assert covered["fire"] == []


# ---- tonight's case: the release-hosttier load (live acceptance, trigger part) -----------------------------------
HOSTTIER = CANON / "runs" / FIXED / "artifacts" / "resin-fixed-resin-release-hosttier-c16"


@pytest.mark.skipif(not HOSTTIER.exists(), reason="the release-hosttier load's records are not on this machine")
def test_the_trigger_fires_on_the_release_hosttier_load():
    """hit rate 0.208 -> 0.343, throughput -4.7%, the rule loops proposed nothing new: T3 fires, in diagnose mode, and
    its text holds the series that show the cause (prefill compute against the uncached prompts, retractions)."""
    from arc import invent_replay as ir
    read = lambda s: ledger.read(FIXED, s)  # noqa: E731
    d = sched_loop.diagnose(INKLING, 16, "release-hosttier")
    o = d["sides"]["ours"]
    done = {"t": o["measured_at"], "points": [{"tput_per_gpu": o["tput_per_gpu"]}], "gpus": ["NVIDIA H200"]}
    trigs = invent.compute(FIXED, INKLING, 16, done, read, d, {"proposed": [], "diagnosed_again": ["x"]}, ir.homes())
    t3 = [t for t in trigs if t["type"] == "T3"]
    assert len(t3) == 1 and t3[0]["numbers"]["lever"] == "host-DRAM prefix tier (write_through)"
    moved = t3[0]["numbers"]["target_moved"][0]
    assert (moved["counter"], moved["baseline"], moved["now"]) == ("cache_hit_rate", 0.2084, 0.3428)
    assert t3[0]["numbers"]["delta_pct"]["tput_per_gpu"] == -4.7
    rows = {r["series"]: r for r in t3[0]["numbers"]["counter_diff"]}
    assert (rows["resin:realtime_tokens{mode=prefill_compute}"]["baseline"],
            rows["resin:realtime_tokens{mode=prefill_compute}"]["now"]) == (17298222.0, 16263972.0)
    assert (rows["resin:uncached_prompt_tokens_histogram:sum"]["baseline"],
            rows["resin:uncached_prompt_tokens_histogram:sum"]["now"]) == (14485219.0, 10938154.0)
    assert (rows["resin:num_retracted_requests"]["baseline"], rows["resin:num_retracted_requests"]["now"]) == (25.0, 69.0)
    text = t3[0]["text"]
    assert "proposed nothing new" in text and "replay after retraction" in text and "T3" in text


def test_names_retraction_needs_the_cause_in_its_own_account():
    good = {"verdict": "levers", "unexplained": "retraction replays ate the tier's saving",
            "levers": [{"mechanism": "x", "explains": "resin:realtime_tokens prefill_compute 16.26M vs uncached 10.94M"}]}
    assert invent.names_retraction(good)["pass"]
    elsewhere = {"verdict": "levers", "unexplained": "host copy cost", "levers": [{"mechanism": "copies"}],
                 "other_gaps": [{"mechanism": "retraction: prefill_compute vs uncached"}]}
    assert not invent.names_retraction(elsewhere)["pass"]


# ---- the rate rule and firing -------------------------------------------------------------------------------------
def _trig(value, sig="m|H200|16|tput_per_gpu|ref-leads", kind="T1"):
    return {"type": kind, "text": "t", "signatures": [{"sig": sig, "value": value}], "explained_by": [], "loads": {}}


def test_a_signature_fires_once_until_its_value_moves_or_its_lever_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setenv("ARC_INVENT", "on")
    led, started = Led(), []
    spawn = lambda rid, iid: started.append(iid)  # noqa: E731
    first = invent.fire("r", [_trig(100.0)], led.record, led.read, spawn)
    assert [x["status"] for x in first] == ["started"] and len(started) == 1
    assert invent.fire("r", [_trig(105.0)], led.record, led.read, spawn) == []  # within 10%
    assert len(invent.fire("r", [_trig(120.0)], led.record, led.read, spawn)) == 1  # moved 20%
    led.record("levers", {"kind": "lever_proposed", "lever": "inv", "status": "rejected",
                          "source": f"invention:{led.read('invent')[-1]['id']}"})
    assert len(invent.fire("r", [_trig(120.0)], led.record, led.read, spawn)) == 1  # its invented lever was rejected


def test_at_most_three_run_at_once_and_queued_ones_start_when_one_is_collected(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setenv("ARC_INVENT", "on")
    led, started = Led(), []
    spawn = lambda rid, iid: started.append(iid)  # noqa: E731
    got = invent.fire("r", [_trig(1.0, sig=f"s{i}") for i in range(5)], led.record, led.read, spawn)
    assert [x["status"] for x in got] == ["started"] * 3 + ["queued"] * 2 and len(started) == 3
    led.record("invent", {"kind": "failed", "id": got[0]["id"]})
    assert invent.start_queued("r", led.record, led.read, spawn) == [got[3]["id"]]


def test_with_the_step_off_triggers_are_recorded_and_never_started(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setenv("ARC_INVENT", "off")
    led, started = Led(), []
    got = invent.fire("r", [_trig(1.0)], led.record, led.read, lambda rid, iid: started.append(iid))
    assert got[0]["status"] == "recorded" and started == [] and led.read("invent")[0]["text"] == "t"


# ---- the step, its checks, the queue, outcomes ------------------------------------------------------------------
def _lever(name="keep retracted KV", cost="CPU: sums over the records"):
    return {"lever": name, "owner_lane": "sched", "mechanism": "m", "explains": "e", "prediction": "+5 to +15%",
            "kill_conditions": "under +3%", "predicted": {"tput_per_gpu": [5, 15]},
            "evidence": [{"path": "records/a.txt", "quote": "alpha"}, {"path": "records/a.txt", "quote": "beta"}],
            "falsify_first": {"what": "w", "cost": cost, "predicted": "p", "kills_if": "k"}}


def test_check_answer_finds_each_missing_part():
    ok = {"verdict": "levers", "levers": [_lever()]}
    assert invent.check_answer(ok, [{"ok": True, "in": "levers[0]", "path": "p", "why": ""}], set()) == ([], {})
    bad = {"verdict": "levers", "levers": [{**_lever(), "predicted": "a lot", "falsify_first": {"what": "w"}}]}
    whole, per = invent.check_answer(bad, [{"ok": False, "in": "levers[0]", "path": "p", "why": "quote not in the file"}],
                                     {"keep retracted kv"})
    assert whole and set(per) == {0}
    assert any("predicted" in p for p in per[0]) and any("falsify_first" in p for p in per[0])
    assert any("already an open lever" in p for p in per[0])


def _home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    d = invent.base_dir("r") / "i1"
    d.mkdir(parents=True)
    trig = {"kind": "trigger", "id": "i1", "type": "T3", "status": "started", "text": "the trigger",
            "signatures": [{"sig": "m|H200|16|lever:L|rejected", "value": "T"}], "loads": {}}
    (d / "trigger.json").write_text(json.dumps(trig))
    snap = d / "snap"
    (snap / "records").mkdir(parents=True)
    (snap / "records" / "a.txt").write_text("alpha beta")
    (snap / "MANIFEST.json").write_text(json.dumps({"files": {"records/a.txt": {}}, "code_commit_full": "c",
                                                    "kb_store_records": 0}))
    monkeypatch.setattr(invent, "live_case", lambda rid, iid, t, homes: {"id": iid, "cutoff": "now", "trigger": t["text"],
                                                                        "reference": None})
    return trig


def _agents(answers):
    calls = []

    class P:
        pid = 0

    def launch(rid, name, brief, ro, usd, meter, model=None, python=False):
        calls.append((name, brief))
        return P(), None, None

    def finish(rid, name, p, proxy, wall):
        return {"text": json.dumps(answers[name.split("-")[0]](len([c for c in calls if c[0].startswith("inv")]))),
                "cost_usd": 1.0, "wall_s": 1.0}
    return launch, finish, calls


def test_a_failed_check_goes_back_once_then_the_lever_joins_the_queue(tmp_path, monkeypatch):
    trig = _home(tmp_path, monkeypatch)
    led = Led()
    led.record("invent", trig)
    first = {"verdict": "levers", "levers": [{**_lever(), "predicted": None}]}
    second = {"verdict": "levers", "levers": [_lever()]}
    launch, finish, calls = _agents({"inv": lambda n: first if n == 1 else second,
                                     "fal": lambda n: {"ran": "r", "result": "15% replay", "killed": False,
                                                       "evidence": []}})
    st = invent.step("r", "i1", launch=launch, finish=finish, homes=[tmp_path], collect_after=False)
    assert st["state"] == "done" and len(st["attempts"]) == 2 and "failed the app's checks" in calls[1][1]
    assert [c[0] for c in calls] == ["inv-i1-a1", "inv-i1-a2", "fal-i1-l1"]
    got = invent.collect("r", led.record, led.read)
    assert got[0]["levers"] == [{"lever": "keep retracted KV", "killed": False, "queued_check": False}]
    lp = [r for r in led.read("levers") if r["kind"] == "lever_proposed"][0]
    assert lp["source"] == "invention:i1" and lp["est_gain_pct"] == 10.0 and lp["predicted"] == {"tput_per_gpu": [5, 15]}
    assert {r["kind"] for r in led.read("invent")} >= {"brief", "result", "check", "check_result"}
    assert invent.collect("r", led.record, led.read) == []  # collected once


def test_a_lever_its_cpu_check_kills_is_proposed_and_rejected_and_a_gpu_check_is_queued(tmp_path, monkeypatch):
    trig = _home(tmp_path, monkeypatch)
    led = Led()
    led.record("invent", trig)
    ans = {"verdict": "levers", "levers": [_lever("A"), _lever("B", cost="GPU job, one load")]}
    launch, finish, _ = _agents({"inv": lambda n: ans, "fal": lambda n: {"ran": "r", "result": "no replay at all",
                                                                         "killed": True, "evidence": []}})
    monkeypatch.setattr(invent, "_kb_result", lambda *a, **k: None)
    invent.step("r", "i1", launch=launch, finish=finish, homes=[tmp_path], collect_after=False)
    invent.collect("r", led.record, led.read)
    st = invent.lever_states(led.read)
    assert st["A"]["status"] == "rejected" and "no replay at all" in st["A"]["evidence"]
    assert st["B"]["status"] == "proposed" and st["B"]["falsify_first"]["cost"] == "GPU job, one load"
    assert [r["kind"] for r in led.read("invent") if r.get("lever") == "B"] == ["check_queued"]


def test_an_invented_levers_gate_outcome_is_checked_against_its_prediction(tmp_path, monkeypatch):
    monkeypatch.setattr(invent, "_kb_result", lambda *a, **k: None)
    led = Led()
    led.record("invent", {"kind": "trigger", "id": "i1", "signatures": []})
    led.record("invent", {"kind": "result", "id": "i1", "cost_usd": 12.5})
    led.record("levers", {"kind": "lever_proposed", "lever": "A", "source": "invention:i1", "status": "proposed",
                          "predicted": {"tput_per_gpu": [5, 15]}, "kill_conditions": "under +3%"})
    led.record("levers", {"kind": "lever_status", "lever": "A", "status": "confirmed", "outcome": {
        "verdict": "confirmed", "delta_pct": {"tput_per_gpu": 8.0}, "load_done_at": "2026-12-04T05:00:00-0800"}})
    got = invent.outcomes("r", [{"lever": "A", "verdict": "confirmed", "why": "+8%"}], led.record, led.read)
    assert got == [{"lever": "A", "verdict": "confirmed", "hit": True}]
    oc = [r for r in led.read("invent") if r["kind"] == "outcome"][0]
    assert oc["cost_usd"] == 12.5 and oc["inside"] == {"tput_per_gpu": True}
    assert invent.outcomes("r", [{"lever": "rule lever", "verdict": "confirmed"}], led.record, led.read) == []


def test_three_rejected_inventions_on_one_signature_are_an_open_gap(tmp_path):
    led = Led()
    for i in range(3):
        led.record("invent", {"kind": "trigger", "id": f"i{i}", "signatures": [{"sig": "S"}]})
        led.record("levers", {"kind": "lever_proposed", "lever": f"L{i}", "source": f"invention:i{i}",
                              "status": "rejected"})
    invent._maybe_open_gap("r", led.record, led.read, {"signatures": [{"sig": "S"}]})
    invent._maybe_open_gap("r", led.record, led.read, {"signatures": [{"sig": "S"}]})
    gaps = [r for r in led.read("invent") if r["kind"] == "open_gap_no_lever"]
    assert len(gaps) == 1 and gaps[0]["rejected"] == ["i0", "i1", "i2"]


def test_the_track_record_prior_counts_every_decided_invented_lever(tmp_path):
    run = tmp_path / "runs" / "x" / "ledger"
    run.mkdir(parents=True)
    rows = [{"kind": "outcome", "id": "a", "lever": "A", "verdict": "confirmed"},
            {"kind": "outcome", "id": "b", "lever": "B", "verdict": "rejected"},
            {"kind": "check_result", "id": "c", "lever": "C", "killed": True},
            {"kind": "check_result", "id": "d", "lever": "D", "killed": False}]
    (run / "invent.jsonl").write_text("".join(json.dumps({"rec": r}) + "\n" for r in rows))
    p, why = invent.track_prior([tmp_path])
    assert p == round(2 / 5, 4) and why[0]["verdict"] == "1 confirmed of 3 decided"
    assert invent.track_prior([tmp_path / "none"])[0] == 0.5


def test_the_orchestrator_ranks_an_invented_lever_with_the_track_record(monkeypatch):
    src = Path(__file__).resolve().parents[1] / "orchestrator.py"
    text = src.read_text()
    assert 'startswith("invention:")' in text and "invent.track_prior()" in text


def test_the_hook_after_a_load_collects_then_fires(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    led = Led()
    monkeypatch.setattr(invent, "compute", lambda *a, **k: [_trig(1.0)])
    from arc import step_structure, switch_audit
    monkeypatch.setattr(step_structure, "propose", lambda *a, **k: [])
    monkeypatch.setattr(switch_audit, "propose", lambda *a, **k: [])
    got = invent.after_load("r", INKLING, 16, {"t": "T"}, led.record, led.read, {"measured": []}, {"sides": {}})
    assert got["computed"] == ["T1"] and got["fired"][0]["status"] == "recorded"  # ARC_INVENT=off under pytest


def test_the_runner_starts_the_invention_after_the_rule_loops_and_records_a_failure(monkeypatch):
    from arc import fixed_bench_run as fbr
    from arc.spec import RunSpec
    spec = RunSpec.model_validate({"model": INKLING, "revision": "ed40e7da625f594fc9c4990f5f66be24873c22d7",
                                   "hardware": {"gpu": "H200", "count": 1},
                                   "workload": {"kind": "agentx", "mode": "official", "conc": [16]}}).model_dump()
    res = {"app_id": "ap-1", "points": [{"conc": 16, "tput_per_gpu": 1.0}], "named_setting": {"name": "release"}}
    monkeypatch.setattr(sched_loop, "after_load", lambda *a, **k: {"measured": [], "proposed": [],
                                                                   "diagnosis": {"sides": {"x": 1}}})
    calls = []
    monkeypatch.setattr(invent, "after_load", lambda rid, model, load, done, record, read, got, diag:
                        calls.append((got, diag)) or {"fired": []})
    led = Led()
    fbr.run("r", spec, "resin", "fixed", [16], job_fn=lambda rid, j: res, log=lambda *a: None, record=led.record,
            read=led.read, setting="release")
    assert calls == [({"measured": [], "proposed": []}, {"sides": {"x": 1}})]  # the diagnosis is handed over, not logged

    def boom(*a):
        raise RuntimeError("no snapshot")
    monkeypatch.setattr(invent, "after_load", boom)
    fbr.run("r", spec, "resin", "fixed", [16], job_fn=lambda rid, j: res, log=lambda *a: None, record=led.record,
            read=led.read, setting="release")
    bad = [r for r in led.read("benchmark") if r["kind"] == "invention_not_run"]
    assert len(bad) == 1 and "no snapshot" in bad[0]["why"]


def test_the_background_step_runs_in_its_own_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    (invent.base_dir("r") / "i1").mkdir(parents=True)
    seen = {}

    class Done:
        returncode = 0
        pid = 42

    monkeypatch.setattr(invent.subprocess, "run", lambda *a, **k: Done())
    monkeypatch.setattr(invent.subprocess, "Popen", lambda argv, **k: seen.update(argv=argv, **k) or Done())
    got = invent.spawn_background("r", "i1")
    assert got["pid"] == 42 and seen["start_new_session"] and seen["env"]["ARC_HOME"] == str(tmp_path)
    assert seen["argv"][:5] == ["systemd-run", "--user", "--scope", "--collect", "--quiet"]
    assert seen["argv"][-6:] == ["arc.invent", "step", "--rid", "r", "--id", "i1"]


def test_t3_carries_the_rule_loops_own_account_of_the_miss(monkeypatch):
    led = Led()
    led.record("levers", {"kind": "lever_proposed", "lever": "L", "lane": "sched", "evidence": "first",
                          "targets": {"cache_hit_rate": "up"}, "status": "proposed"})
    led.record("levers", {"kind": "lever_status", "lever": "L", "status": "rejected", "outcome": {
        "verdict": "rejected", "why": "throughput -4.7%", "load_done_at": "T",
        "against": {"tput_per_gpu": 4889.6, "cache_hit_rate": 0.2084, "setting": "release"},
        "measured": {"tput_per_gpu": 4659.3, "cache_hit_rate": 0.3428}, "delta_pct": {"tput_per_gpu": -4.7}}})
    monkeypatch.setattr(invent, "_baseline_side", lambda *a: {"records": "not measured"})
    side = {"tput_per_gpu": 1.0, "measured_at": "T", "records": "not measured", "source": {}}
    d = {"sides": {"ours": {**side, "setting": "x"}, "ref": dict(side, engine="vllm")}}
    rr = {"proposed": [], "explained": [{"lever": "L", "ate_the_gain": "re-read after retraction", "terms": {"a": 1}}]}
    trigs = invent.compute("r", INKLING, 16, {"t": "T", "points": [{}]}, led.read, d, rr, [])
    t3 = [t for t in trigs if t["type"] == "T3"][0]
    assert "re-read after retraction" in t3["text"] and t3["numbers"]["rule_explanation"]["terms"] == {"a": 1}
