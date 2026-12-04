"""A model's customer Results (arc/model_results.py): ours against the reference at the same load with every standard
metric and its record line, the cost at measured throughput from our own Modal bill (never a price), and what is live
from the launch endpoint's records (live only once an endpoint record says so)."""
from __future__ import annotations

import json

import pytest

from arc import kb, ledger, model_results, spend, stages_app


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(kb, "load", lambda: [])
    monkeypatch.delenv("ARC_APP_HOMES", raising=False)
    monkeypatch.setattr(stages_app, "_worktrees", lambda: [])
    monkeypatch.setattr(stages_app, "_homes", None)
    monkeypatch.setattr(stages_app, "_index", None)
    monkeypatch.setattr(stages_app, "_ttl", {})
    monkeypatch.setattr(stages_app, "_per_model", {})
    stages_app._cache.clear()
    run, fb = "res-x", "fixedbench-x"
    for r in (run, fb):
        (tmp_path / "runs" / r).mkdir(parents=True)
        (tmp_path / "runs" / r / "spec.json").write_text(json.dumps({"model": "m/x", "hardware": {"gpu": "H200", "count": 1}}))
    ledger.append(run, "notes", {"kind": "note"})
    ledger.append(fb, "benchmark", {"t": "2026-12-03T20:20:20-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "vllm", "conc": 16,
                                    "app_id": "ap-ref", "wall_minutes": 120.0, "gpus": ["NVIDIA H200"],
                                    "points": [{"conc": 16, "tput_per_gpu": 10000.0, "output_tput_per_gpu": 100.0, "p90_intvty": 4.0, "p90_ttft": 200.0,
                                                "p50_itl": 0.1, "cache_hit_rate": 0.25, "valid": True}]})
    ledger.append(fb, "benchmark", {"t": "2026-12-03T21:10:32-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "resin", "conc": 16,
                                    "named_setting": {"name": "release"}, "app_id": "ap-ours", "wall_minutes": 60.0, "gpus": ["NVIDIA H200"],
                                    "synthetic_al": None,
                                    "points": [{"conc": 16, "tput_per_gpu": 5000.0, "output_tput_per_gpu": 50.0, "p90_intvty": 2.0, "p90_ttft": 400.0,
                                                "p50_itl": 0.09, "cache_hit_rate": 0.2, "acceptance_length": 2.3, "valid": True}]})
    bill = tmp_path / "billing_cache.json"
    bill.write_text(json.dumps({"rows": [{"object_id": "ap-ours", "interval_start": "2026-12-04T05:00:00", "cost": "6.0"},
                                         {"object_id": "ap-other", "interval_start": "2026-12-04T05:00:00", "cost": "99"}]}))
    monkeypatch.setattr(spend, "CACHE", bill)
    monkeypatch.setattr(model_results, "MODELS", {"x": ("m/x", run)})
    monkeypatch.setattr(stages_app, "settings_registry", lambda run: [])
    import arc.app_api as app_api
    monkeypatch.setattr(app_api, "results_points", lambda run: [])
    return tmp_path


def test_every_standard_metric_of_the_same_load_with_its_record_line(home):
    d = model_results.results("x")
    (c,) = d["comparison"]
    rows = {r["key"]: r for r in c["rows"]}
    assert c["conc"] == 16 and c["ours"]["line"] == 2 and c["reference"]["line"] == 1
    assert c["ours"]["file"] is None or "benchmark" in str(c["ours"]["file"])
    assert rows["tput_per_gpu"]["ours"] == 5000.0 and rows["tput_per_gpu"]["reference"] == 10000.0 and rows["tput_per_gpu"]["ratio"] == 0.5
    assert rows["p50_itl"]["ours"] == 90.0 and rows["p50_itl"]["unit"] == "ms"   # seconds in the record, ms on the page
    assert rows["acceptance_length"]["reference"] is None and rows["acceptance_length"]["ratio"] is None   # not measured, never compared
    assert "p50_ttft" not in rows   # measured by neither: no row


def test_the_cost_is_our_own_bill_over_each_kind_of_token_and_never_a_price(home):
    d = model_results.results("x")
    o, r = d["comparison"][0]["cost"]["ours"], d["comparison"][0]["cost"]["reference"]
    assert o["billed"] == 6.0 and o["usd_per_gpu_hour"] == 6.0   # $6 over 60 minutes on one GPU: the other app's cost is not ours
    k = {x["kind"]: x for x in o["kinds"]}
    assert k["every token (prompt and output together)"]["usd_per_1m"] == round(6.0 / (5000.0 * 3600) * 1e6, 4)   # exact: the bill over every token
    assert all(x["usd_per_1m"] is None for n, x in k.items() if not n.startswith("every token"))   # never the whole hour on one kind
    assert o["attribution"]["measured"] is False
    assert k["prompt tokens, from the prefix cache"]["tok_s_gpu"] == round((5000 - 50) * 0.2, 1)
    assert k["prompt tokens, not from the cache"]["tok_s_gpu"] == round((5000 - 50) * 0.8, 1)
    assert r["billed"] is None and "not in our bill" in r["why"]   # no bill, no cost: never the list price in its place
    assert "owner" in d["live"]["price"]
    assert o["check"]["list_usd_per_gpu_hour"] == round(0.001386 * 3600, 4) and abs(o["check"]["vs_list"] - (6.0 / 4.9896 - 1)) < 1e-3
    assert o["check"]["full_hours_usd_per_gpu"] == [] and o["check"]["bill_implies_minutes"] is None   # one billed hour: none in full
    assert len(o["check"]["flags"]) == 1 and "list rate" in o["check"]["flags"][0]   # $6.00 is +20.2% from $4.9896: flagged


def test_a_rate_on_a_wall_time_shorter_than_the_apps_life_is_flagged(home, monkeypatch):
    """The lead, Dec 4: the bill covers the app's whole life (image load, warm-up, the window); a wall time shorter than that
    inflates the $/GPU-hour. The hours billed in full say how long the app ran; the list rate is the second check."""
    bill = home / "billing_cache.json"
    bill.write_text(json.dumps({"rows": [{"object_id": "ap-ours", "interval_start": f"2026-12-04T0{h}:00:00", "cost": c}
                                         for h, c in ((1, "3.0"), (2, "6.0"), (3, "6.0"), (4, "3.0"))]}))   # 3 hours of app life, record says 60 min
    o = model_results.results("x")["comparison"][0]["cost"]["ours"]
    assert o["usd_per_gpu_hour"] == 18.0 and o["check"]["bill_implies_minutes"] == 180.0
    assert len(o["check"]["flags"]) == 2 and "wrong time" in o["check"]["flags"][1]


def test_live_only_once_an_endpoint_record_says_so(home):
    rd = home / "runs" / "launch-x-h200x1" / "ledger"
    rd.mkdir(parents=True)
    recs = [{"t": "2026-12-04T00:36:39-0800", "kind": "release_built", "version": "rel-1", "engine_commit": "b49eb730aa", "setting": "release"},
            {"t": "2026-12-04T00:36:45-0800", "kind": "key_added", "key_id": "k1", "summary": "key k1 added"},
            {"t": "2026-12-04T00:36:54-0800", "kind": "deploy_started", "version": "rel-1"}]
    (rd / "releases.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    L = model_results.results("x")["live"]
    assert not L["live"] and L["state"] == "deploy started" and L["built"]["version"] == "rel-1"
    assert all(s["kind"] != "key_added" for s in L["steps"])   # keys are never read onto the page
    with open(rd / "releases.jsonl", "a") as f:
        f.write(json.dumps({"t": "2026-12-04T01:00:00-0800", "kind": "endpoint", "model": "m/x", "url": "https://e.example", "status": "live"}) + "\n")
    L = model_results.results("x")["live"]
    assert L["live"] and L["url"] == "https://e.example" and L["steps"][-1]["source"]["line"] == 4
    assert not L["serving"]   # no current record names its version yet


def test_a_private_test_serves_without_being_live(home):
    """Dec 4 06:09: a release with a partial sweep is the current release under the stable name, its endpoint record
    "private test, not a launch candidate": Try it talks to it; "Live, private" waits for the launch rule."""
    rd = home / "runs" / "launch-x-h200x1" / "ledger"
    rd.mkdir(parents=True)
    recs = [{"t": "2026-12-04T06:03:19-0800", "kind": "release_built", "version": "rel-2", "setting": "fast"},
            {"t": "2026-12-04T06:09:04-0800", "kind": "current", "version": "rel-2", "url": "https://stable"},
            {"t": "2026-12-04T06:09:04-0800", "kind": "endpoint", "version": "rel-2", "url": "https://stable", "setting": "fast",
             "status": "private test, not a launch candidate"}]
    (rd / "releases.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    L = model_results.results("x")["live"]
    assert L["serving"] and not L["live"] and L["url"] == "https://stable"
    with open(rd / "releases.jsonl", "a") as f:
        f.write(json.dumps({"t": "2026-12-04T07:00:00-0800", "kind": "release_stopped", "version": "rel-2"}) + "\n")
    assert not model_results.results("x")["live"]["serving"]


def test_a_lever_named_by_id_is_read_and_a_note_without_a_name_is_skipped(home):
    """The live-routes check, Dec 4: lane I's run page answered 500 because its older lever records name the lever "id"."""
    from arc import runs
    ledger.append("lane-i", "levers", {"kind": "lever", "id": "k-group", "status": "measured on a branch, not merged",
                                       "what": "fixed-K kernel", "result": "chunk dependence gone", "numbers": {"top1": 0.92}})
    ledger.append("lane-i", "levers", {"kind": "lever_note", "text": "a note"})
    assert [e["lever"] for e in runs.levers("lane-i")] == ["k-group"]
    (home / "runs" / "lane-i" / "spec.json").write_text(json.dumps({"model": "m/x", "hardware": {"gpu": "H200", "count": 1}}))
    stages_app._index = None
    monkey = model_results._levers("res-x")
    assert monkey and monkey[0]["result"] == "chunk dependence gone" and monkey[0]["numbers"] == {"numbers": {"top1": 0.92}}


def test_the_cost_by_kind_comes_from_the_gpus_own_time_by_phase_with_its_bounds(home):
    """The lead, Dec 4: split the load's GPU time by what the GPU was doing (ours: resin:forward_execution_seconds by
    phase), cost per 1M of a kind = billed $/GPU-hour x the phase's share / the kind's tokens per GPU-hour. Mixed steps
    count as prefill: output's figure is a floor, the prompt's a ceiling. vLLM, with no GPU time by phase, is not split."""
    a = home / "runs" / "fixedbench-x" / "analysis"
    a.mkdir(parents=True)
    (a / "time_accounting_c16_ours_vs_vllm.json").write_text(json.dumps({
        "ours": {"window_s": 3600.0, "measured": {
            "gpu_time_by_phase": {"source": "x/server_metrics_export.csv", "seconds": {"prefill": 900.0, "decode": 100.0}, "busy_s": 1000.0,
                                  "share": {"prefill": 0.9, "decode": 0.1}, "caveat": "mixed steps count as prefill"},
            "tokens_by_kind": {"uncached_prompt_completed": 900000.0, "generation_completed": 1000.0, "prefill_cache": 5000.0, "prefill_compute": 950000.0}}},
        "ref": {"window_s": 3600.0, "measured": {"request_time_by_phase": {"seconds": {"prefill": 10.0, "decode": 90.0}, "lacks": "vLLM exports no GPU-execution time by phase"}}}}))
    at = model_results.results("x")["comparison"][0]["cost"]["ours"]["attribution"]
    rows = {r["phase"]: r for r in at["rows"]}
    assert at["measured"] and rows["decode"]["usd_per_1m"] == round(6.0 * 0.1 / 1000.0 * 1e6, 4) and rows["decode"]["bound"] == "at least"
    assert rows["prefill"]["usd_per_1m"] == round(6.0 * 0.9 / 900000.0 * 1e6, 4) and rows["prefill"]["bound"] == "at most"
    assert rows[None]["usd_per_1m"] is None   # cached prompt tokens: no GPU time of their own, so no cost of their own
    assert "prefill" in at["caveat"] and at["replay"] == 950000.0


def test_a_gate_named_by_label_is_read_and_other_gate_stream_records_are_not_gates(home):
    """The live-routes check, Dec 4 01:26: lane I's run page still answered 500 (KeyError 'request'): its gate records
    name themselves by "label", and its gate stream also holds a plan, a measurement and an erratum."""
    from arc import runs
    ledger.append("lane-i", "gate", {"kind": "plan", "label": "the plan"})
    ledger.append("lane-i", "gate", {"kind": "gate_verdict", "label": "qualification", "pass": False, "commit": "abc"})
    ledger.append("lane-i", "gate", {"kind": "measurement", "label": "chunk A/B"})
    assert [g["request"] for g in runs.gates("lane-i")] == ["qualification"]
    ledger.append("lane-i", "levers", {"kind": "lever", "id": "k-group", "status": "measured"})
    assert runs.levers("lane-i")[0]["lever"] == "k-group"


def test_a_later_load_of_another_setting_never_replaces_the_releases_load(home, monkeypatch):
    """Dec 4 02:15: release-hosttier's fixed-benchmark load (4,659.3) arrived after the release's (4,889.6) at the same
    16 users; both loads keep their own point (one tag per load), and ours against vLLM stays the release's."""
    ledger.append("fixedbench-x", "benchmark", {"t": "2026-12-04T02:15:48-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "resin", "conc": 16,
                                                "named_setting": {"name": "release-hosttier"}, "app_id": "ap-h", "wall_minutes": 60.0, "gpus": ["NVIDIA H200"],
                                                "points": [{"conc": 16, "tput_per_gpu": 4659.3, "valid": True}]})
    monkeypatch.setattr(stages_app, "settings_registry", lambda run: [
        {"name": "release", "gate": "passed", "engine_commit": "b49eb730", "source": {"file": "infra/launcher/x.json"}, "superseded": [], "scores": [], "serving_sessions": [], "facts_text": "", "from": "", "status": "", "measured_on": None},
        {"name": "release-hosttier", "gate": "waiting", "engine_commit": None, "source": {"file": "infra/launcher/x.json"}, "superseded": [],
         "scores": [], "serving_sessions": [], "facts_text": "", "from": "", "status": "", "measured_on": None}])
    stages_app._ttl.clear()
    ours = [p for p in stages_app.fixed_points("res-x") if p["role"] == "ours"]
    assert sorted(p["tput_per_gpu"] for p in ours) == [4659.3, 5000.0] and len({p["tag"] for p in ours}) == 2
    d = model_results.results("x")
    assert d["comparison"][0]["ours"]["setting"] == "release"
    assert {s["name"]: [x["tput_per_gpu"] for x in s["speed"]] for s in d["settings"]}["release-hosttier"] == [4659.3]


def test_each_settings_scored_load_carries_its_gate_and_the_launch_rules_verdict(home, monkeypatch):
    """The lead, Dec 4 03:05: the candidates' scored loads as they land, each against vLLM with its gate verdict and the
    launch rule's (launchable only when its gate passed and its total tok/s/GPU is at or above vLLM's at the same load)."""
    ledger.append("fixedbench-x", "benchmark", {"t": "2026-12-04T04:20:00-08:00", "kind": "load_done", "benchmark": "fixed", "engine": "resin", "conc": 16,
                                                "named_setting": {"name": "fast"}, "app_id": "ap-f", "wall_minutes": 60.0, "gpus": ["NVIDIA H200"],
                                                "points": [{"conc": 16, "tput_per_gpu": 11000.0, "p90_intvty": 4.2, "p90_ttft": 150.0, "valid": True}]})
    base = {"source": {"file": "infra/launcher/x.json"}, "superseded": [], "scores": [], "serving_sessions": [], "facts_text": "", "from": "",
            "status": "", "measured_on": None, "engine_commit": None}
    monkeypatch.setattr(stages_app, "settings_registry", lambda run: [{**base, "name": "release", "gate": "passed"}, {**base, "name": "fast", "gate": "passed"}])
    stages_app._ttl.clear()
    c = {x["setting"]: x for x in model_results.results("x")["candidates"]}
    assert set(c) == {"release", "fast"}
    assert c["fast"]["launch_rule"]["launchable"] is True and c["fast"]["rows"][0]["ratio"] == 1.1
    assert c["release"]["launch_rule"]["launchable"] is False and "50.0% short" in c["release"]["launch_rule"]["why"]
    assert c["fast"]["ours"]["line"] == 3 and c["fast"]["reference"]["line"] == 1


def test_the_launch_codes_own_verdict_is_used_when_it_judges_this_very_load(home, monkeypatch):
    """lane-launch-endpoint 959f8196: infra.launcher.launch.verdict(model, setting) works for every model; the page reads
    it when its citation names the candidate's own load, and otherwise works the rule out on the load's record."""
    import types
    from infra.launcher import launch as L
    base = {"source": {"file": "infra/launcher/x.json"}, "superseded": [], "scores": [], "serving_sessions": [], "facts_text": "", "from": "",
            "status": "", "measured_on": None, "engine_commit": None}
    monkeypatch.setattr(stages_app, "settings_registry", lambda run: [{**base, "name": "release", "gate": "passed"}])
    monkeypatch.setattr(L, "verdict", lambda model, setting=None: {
        "launchable": False, "why": "the launch code's words", "note": "forced acceptance", "conc": 16,
        "ours": {"record": "runs/fixedbench-x/ledger/benchmark.jsonl record 2 (t, app ap-ours)"}}, raising=False)
    stages_app._ttl.clear()
    (c,) = model_results.results("x")["candidates"]
    assert {k: v for k, v in c["launch_rule"].items() if v is not None} == {"launchable": False, "why": "the launch code's words",
                                                                            "by": "infra/launcher/launch.py verdict", "conc": 16, "note": "forced acceptance"}
    monkeypatch.setattr(L, "verdict", lambda model, setting=None: {"launchable": True, "why": "another load",
                                                                   "ours": {"record": "runs/fixedbench-x/ledger/benchmark.jsonl record 9 (t)"}})
    stages_app._ttl.clear()
    (c,) = model_results.results("x")["candidates"]
    assert c["launch_rule"]["by"] != "infra/launcher/launch.py verdict" and c["launch_rule"]["launchable"] is False   # not this load: worked out on its record


def test_every_named_setting_in_the_registries_has_a_short_human_label():
    """The lead, Dec 4: the candidates are named by what is different about them ('Fast attention'), never by their ids;
    every named setting of every model's registry carries a short label (the id stays in Sources)."""
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "infra" / "launcher"
    seen = 0
    for f in sorted(root.glob("*.json")):
        d = json.loads(f.read_text())
        for name, st in ((d.get("settings") or {}) if isinstance(d, dict) else {}).items():
            seen += 1
            lab = st.get("label") if isinstance(st, dict) else None
            assert isinstance(lab, str) and lab.strip() and len(lab) <= 40 and lab != name, f"{f.name}: setting {name!r} needs a short human label"
            assert not re.search(r"\([A-Za-z0-9_.-]+\)", lab) and name.lower() not in lab.lower() or lab.lower() == name.lower().replace("-", " "), \
                f"{f.name}: setting {name!r}'s label {lab!r} carries an id (the lead, Dec 4: no parenthesised ids)"
    assert seen >= 10


def test_steering_reads_a_lever_named_by_id_and_skips_one_named_by_neither(home):
    """The live-routes loop, Dec 4: /v1/runs/lane-i-qual-r1/proposals answered 500 (KeyError 'lever' in
    steering._lever_status): lane I-b's six records name the lever "id"."""
    from arc import steering
    ledger.append("lane-i", "levers", {"kind": "lever", "id": "sm90-batch-invariant-bf16-gemm", "owner": "lane I-b", "status": "open (post-launch)",
                                       "what": "batch-invariant GEMM", "rule": "r"})
    ledger.append("lane-i", "levers", {"kind": "lever_note", "status": "x"})
    assert steering._lever_status("lane-i") == {"sm90-batch-invariant-bf16-gemm": "open (post-launch)"}


def test_the_sweep_says_queued_apart_from_measuring(home, monkeypatch):
    """The sched lane (lane-inkling-sweep f8b3c029): a posted load is queued until its GPU lease is acquired, then
    measuring; pending items without a state (older code) were all started loads."""
    monkeypatch.setattr(stages_app, "pending", lambda run: [
        {"what": "fixed benchmark, ours, setting fast, 32 users", "state": "measuring", "since": 1.0, "run_id": "fb"},
        {"what": "fixed benchmark, vllm, 64 users", "state": "queued", "since": 2.0, "run_id": "fb"},
        {"what": "fixed benchmark, ours, 128 users", "since": 3.0, "run_id": "fb"}])
    m = model_results._sweep("res-x", [])["measuring"]
    assert [(x["side"], x["setting"], x["conc"], x["state"]) for x in m] == [("ours", "fast", 32, "measuring"), ("reference", None, 64, "queued"),
                                                                            ("ours", None, 128, "measuring")]


def test_the_headline_load_leads_when_a_sweep_load_is_newer(home):
    """Dec 4 06:15: a 1-user load of the sweep landed after the 16-user ones and the hero switched to it; the page leads
    with InferenceX AgentX's 16 users, every other load in the sweep."""
    fb = "fixedbench-x"
    for eng, tp in (("vllm", 900.0), ("resin", 800.0)):
        ledger.append(fb, "benchmark", {"t": "2026-12-04T06:10:00-08:00", "kind": "load_done", "benchmark": "fixed", "engine": eng, "conc": 1,
                                        "named_setting": {"name": "release"} if eng == "resin" else None, "app_id": f"ap-{eng}-1", "gpus": ["NVIDIA H200"],
                                        "points": [{"conc": 1, "tput_per_gpu": tp, "p90_intvty": 90.0, "valid": True}]})
    d = model_results.results("x")
    assert [c["conc"] for c in d["comparison"]] == [16, 1]


def test_a_published_reference_with_a_gpu_count_does_not_break_the_cost(home):
    """Dec 4: reference_published records carry gpus as a count (4), not a list of names; once references count in the
    sweep, _cost took len() of the count and /results answered 500."""
    ledger.append("fixedbench-x", "benchmark", {"t": "2026-12-04T09:16:44-0800", "kind": "reference_published", "engine": "vllm", "users": 1,
                                                "tput_per_gpu": 900.0, "gpus": 4, "valid": True})
    n = len((ledger.ROOT / "runs" / "fixedbench-x" / "ledger" / "benchmark.jsonl").read_text().splitlines())
    c = model_results._cost({"run_id": "fixedbench-x", "line": n, "metrics": {"tput_per_gpu": 900.0}})
    assert c["billed"] is None and "no Modal app" in c["why"]
