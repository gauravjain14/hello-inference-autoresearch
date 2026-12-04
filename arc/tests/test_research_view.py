"""The research view (arc/research_view.py, GET /app/research/{slug}) on a made-up home: every section from its
records with sources, the worst load over time, open hypotheses against experiments by verdict, the step's four
causes summing to it, what needs the owner with links, and the ship blockers."""
from __future__ import annotations

import json

import pytest


def put(root, run, stream, recs):
    from arc import ledger
    for r in recs:
        ledger.append(run, stream, r)


@pytest.fixture
def home(monkeypatch, tmp_path):
    from arc import alerts, gpu_lease, ledger, runs
    from infra.launcher import launch
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    fb = "fixedbench-inkling-2-mini-h200x1-test"

    def load(t, engine, users, tput, setting=None):
        return {"t": t, "kind": "load_done", "measured": "measured", "engine": engine, "conc": users,
                "named_setting": {"name": setting} if setting else None,
                "points": [{"conc": users, "tput_per_gpu": tput, "valid": True}]}
    put(tmp_path, fb, "predictions", [{"t": "2026-12-04T01:00:00-0800", "kind": "prediction", "setting": "s-a",
                                       "before": "s-a's load starts", "tput_per_gpu": "9,000-12,000; wrong if under 8,000"},
                                      {"t": "2026-12-04T09:00:00-0800", "kind": "prediction", "setting": "s-next",
                                       "before": "s-next's load starts", "tput_per_gpu": "12,000; wrong if under 10,000"}])
    put(tmp_path, fb, "benchmark", [load("2026-12-04T00:00:00-0800", "vllm", 16, 10000.0),
                                    load("2026-12-04T02:00:00-0800", "resin", 16, 7000.0, "s-a"),
                                    load("2026-12-04T03:00:00-0800", "resin", 16, 12000.0, "s-b"),
                                    load("2026-12-04T04:00:00-0800", "vllm", 1, 16000.0),
                                    load("2026-12-04T05:00:00-0800", "resin", 1, 13000.0, "s-b"),
                                    {"t": "2026-12-04T06:00:00-0800", "kind": "load_stopped", "engine": "resin", "conc": 8,
                                     "label": "lane-bench-fixed-s-b-c8", "why": "held by the lead for a gate"}])
    put(tmp_path, fb, "levers", [{"t": "2026-12-04T01:00:00-0800", "kind": "lever_proposed", "lever": "host tier",
                                  "est_gain_pct": 8.0, "rank": 1, "lane": "sched", "status": "proposed"},
                                 {"t": "2026-12-04T01:00:00-0800", "kind": "lever_proposed", "lever": "fused mix",
                                  "est_gain_pct": 3.0, "rank": 2, "lane": "kernel", "status": "proposed"},
                                 {"t": "2026-12-04T02:00:00-0800", "kind": "lever_status", "lever": "host tier",
                                  "status": "testing", "setting": "s-b", "lane": "sched", "evidence": "tried as s-b"},
                                 {"t": "2026-12-04T03:00:00-0800", "kind": "lever_status", "lever": "fused mix",
                                  "status": "rejected", "lane": "kernel", "evidence": "slower by 2%"}])
    put(tmp_path, fb, "invent", [{"t": "2026-12-04T07:00:00-0800", "kind": "check_queued", "id": "t1", "lever_index": 0,
                                  "lever": "snapshots mid-chunk", "predicted": "+5% at 8 users", "kills_if": "hits < 50%"},
                                 {"t": "2026-12-04T07:10:00-0800", "kind": "check_queued", "id": "t1", "lever_index": 1,
                                  "lever": "a bigger pool", "predicted": "+2%", "kills_if": "no misses"},
                                 {"t": "2026-12-04T07:20:00-0800", "kind": "check_result", "id": "t1", "lever_index": 1,
                                  "lever": "a bigger pool", "killed": True, "result": "no misses at all", "agent": "fal-1"}])
    put(tmp_path, "launch-inkling-2-mini-h200x1", "alerts", [
        {"kind": "quality_alert", "scope": "release:rel-a", "level": "warning", "title": "Decode disagrees with prefill",
         "summary": "up to 33 nats"}])
    (tmp_path / "state").mkdir(exist_ok=True)
    (tmp_path / "state" / "kb.jsonl").write_text(json.dumps({"rec": {
        "t": "2026-12-04T08:00:00-0800", "id": "inkling2-decode-gemv-rejected", "kind": "lever_result",
        "claim": "A GEMV for the decode projections was slower than the GEMM at 8 rows. Measured on 1 H200.",
        "effect": {"verdict": "rejected", "delta_pct": -4.0}, "measured_by": "kernel lane"}, "sha": "x"}) + "\n")
    roof = tmp_path / "runs" / "inkling-2-mini-h200x1" / "analysis"
    roof.mkdir(parents=True)
    (roof / "roofline.json").write_text(json.dumps({"generated": "2026-12-04", "assumptions": [],
        "hardware": {"gpu": "H200", "count": 1, "quantities": {"hbm_read_tbs": {"value": 4.36, "label": "measured"}}},
        "rows": [{"id": "1 GPU/decode/1@227000", "layout": "1 GPU", "phase": "decode", "users": 1, "context": 227000,
                  "bounds_ms": {"memory": {"value": 4.6112, "inputs": {"memory_GB": 20.105, "kv_GB": 8.536}},
                                "compute": {"value": 0.0784}, "network": {"value": 0.0}},
                  "bound_ms": 4.6112, "binds": "memory", "measured_ms": {"value": 12.26, "source": "D-b1-1"},
                  "gap_x": 2.66, "runs_today": {"can": True}}]}))
    prof = tmp_path / "runs" / "profile-inkling2-mini-h200x1-test" / "analysis"
    prof.mkdir(parents=True)
    (prof / "D-b1-1-kernel-cost-fit.json").write_text(json.dumps({"a_us": 3.3, "bw_eff_TBps": 2.5, "by_context": {
        "8192": {"N": 1364.0, "N_a_ms": 4.5, "bytes_GB": 11.9, "kernel_ms": 9.05, "sites": {}},
        "227000": {"N": 1369.0, "N_a_ms": 4.5177, "bytes_GB": 20.24, "kernel_ms": 12.26, "sites": {
            "experts": {"ms": 4.0, "N_a_ms": 0.3, "bytes_ms": 3.5, "residual_ms": 0.2, "launches": 96, "GB": 9.0},
            "attention, global": {"ms": 3.0, "N_a_ms": 0.2, "bytes_ms": 1.0, "residual_ms": 1.8}}}}}))
    gl = tmp_path / "leases.jsonl"
    gl.write_text("")
    monkeypatch.setattr(gpu_lease, "LOG", gl)
    monkeypatch.setattr(gpu_lease, "_active", lambda recs: {"L1": {"label": "lane-bench-inkling-decode-gemv", "gpus": 1,
                                                                    "t": "2026-12-04T08:30:00-0800"},
                                                             "L2": {"label": "run-deepseek-x", "gpus": 4}})
    monkeypatch.setattr(gpu_lease, "queue", lambda recs, now=None: [{"label": "lane-bench-fixed-inkling-c32", "gpus": 1,
                                                                     "waited_s": 600}])
    monkeypatch.setattr(runs, "list_ids", lambda: ["inkling-2-mini-h200x1-1204-1"])
    from arc import steering
    monkeypatch.setattr(steering, "view", lambda rid, w=0.0: {"proposals": [
        {"id": "p1", "status": "proposed", "title": "raise the prefill budget"}, {"id": "p0", "status": "approved"}]})
    monkeypatch.setattr(alerts, "states", lambda read=None: {
        ("default-slo_burn", "slo:availability"): {"state": "firing", "alert": "slo_burn", "summary": "burning",
                                                   "t": "2026-12-04T08:40:00-0800"}})
    monkeypatch.setattr(launch, "verdict", lambda model, setting=None, registry=None: {
        "launchable": False, "setting": "s-b", "gate": "passed", "status": "not a launch candidate",
        "loads": [{"users": 1, "ratio": 0.8125, "ok": False, "ours": {"record": "r5"}, "vllm": {}},
                  {"users": 2, "ratio": None, "ours": None, "vllm": None}]})
    from arc import research_view as RV
    # this module's own sections, each from the records (research() serves model_research's base with the roofline and
    # the headroom from here: tested below)
    m = {**RV.MODELS["inkling-2-mini"], "slug": "inkling-2-mini"}
    return {"errors": {}, **{name: fn(m) for name, fn in RV.SECTIONS.items()}}, RV


def test_every_section_is_there_with_sources_and_no_error(home):
    r, RV = home
    assert r["errors"] == {}
    for name in RV.SECTIONS:
        assert r[name] is not None and "sources" in r[name], name
    assert r["goal"]["loads"] == [1, 2, 4, 8, 16] and "1 point below" in r["goal"]["quality_rule"]
    assert r["goal"]["sentence"].startswith("Beat vLLM at every load from 1 to 16 users")


def test_the_loads_take_our_best_per_load_and_the_worst_ratio_over_time(home):
    r, _ = home
    rows = {x["users"]: x for x in r["loads"]["rows"]}
    assert rows[16]["ours"]["setting"] == "s-b" and rows[16]["ratio"] == 1.2 and rows[1]["ratio"] == 0.812
    assert rows[2]["ours"] is None and r["loads"]["worst"] == {"users": 1, "ratio": 0.812}
    assert [(p["worst_ratio"], p["users"]) for p in r["loads"]["series"]] == [(0.7, 16), (1.2, 16), (0.812, 1)]
    assert rows[16]["ours"]["record"]["line"] == 3


def test_open_hypotheses_and_who_is_on_what(home):
    r, _ = home
    hyps = {h["hypothesis"]: h for h in r["now_testing"]["hypotheses"]}
    assert hyps["snapshots mid-chunk"]["prediction"] == "+5% at 8 users" and hyps["snapshots mid-chunk"]["resolves_when"]
    assert "a bigger pool" not in hyps  # its check resolved it
    assert hyps["host tier"]["prediction"] == "8.0% (estimated)" and "s-b" in hyps["host tier"]["resolves_when"]
    assert "s-next" in hyps and "s-a" not in hyps  # a prediction whose load came is no longer open
    who = {a["who"]: a["state"] for a in r["now_testing"]["agents"]}
    assert who == {"lane-bench-inkling-decode-gemv": "running", "lane-bench-fixed-inkling-c32": "queued"}


def test_experiments_newest_first_with_verdicts_titles_and_sources(home):
    r, _ = home
    items = r["experiments"]["items"]
    by = {i["hypothesis"]: i for i in items}
    assert by["a bigger pool"]["verdict"] == "rejected" and by["a bigger pool"]["prediction"] == "+2%"
    assert by["fused mix"]["verdict"] == "rejected" and by["host tier"]["verdict"] == "open"
    assert by["s-a"]["verdict"] == "rejected"  # 7,000 under its own 'wrong if under 8,000'
    assert by["inkling2-decode-gemv-rejected"]["verdict"] == "rejected"
    assert by["inkling2-decode-gemv-rejected"]["title"].startswith("A GEMV for the decode projections")
    assert any(i.get("operator") and "held by the lead" in i["result"] for i in items)
    assert by["Decode disagrees with prefill"]["verdict"] == "open"
    whens = [i["when"] for i in items if "T" in str(i["when"])]
    assert whens == sorted(whens, reverse=True)
    assert all(len(i["title"]) <= 140 and i["sources"] for i in items)


def test_headroom_splits_the_step_into_four_causes_that_sum_to_it_and_ranks_the_levers(home):
    r, RV = home
    h = r["headroom"]
    assert h["step"]["context"] == 227000 and h["step"]["kernel_ms"] == 12.26
    causes = {c["cause"]: c["ms"] for c in h["by_cause"]}
    assert causes["reading at the hardware's full rate"] == 4.611  # the roofline's memory bound of the same step
    assert causes["reading below the full rate"] == round(20.24 / 2.5 - 4.6112, 3)
    assert causes["small-operation latency (1,369 kernels)"] == 4.518
    assert sum(causes.values()) == pytest.approx(12.26, abs=0.002)
    assert [s["site"] for s in h["sites"]] == ["experts", "attention, global"]
    assert [lv["lever"] for lv in h["levers"]] == ["host tier", "fused mix"] and h["levers"][1]["status"] == "rejected"


def test_needs_you_links_each_item_and_ship_lists_its_blockers(home):
    r, _ = home
    kinds = {(i["kind"], i.get("href")) for i in r["needs_you"]["items"]}
    assert ("proposal", "/run/inkling-2-mini-h200x1-1204-1") in kinds and ("alert", "/alerts") in kinds
    assert ("decision", "/research/inkling-2-mini#ship") in kinds
    s = r["ship"]
    assert s["launchable"] is False
    whats = [b["what"] for b in s["blockers"]]
    assert whats[0] == "1 user: 0.812x of vLLM" and "2 users: not measured (ours) (vLLM)" in whats
    assert any("not measured" in w for w in whats) and any(b["kind"] == "quality" for b in s["blockers"])


def test_both_routes_serve_one_view_model_researchs_base_with_the_roofline_and_headroom(home, monkeypatch):
    """The lead (Dec 4): one research module. GET /app/research/{slug} and GET /app/models/{slug}/research serve the
    same view: model_research's base (one setting at every load, others behind other_settings), with the roofline and
    the headroom against the roofline's floor. No other setting's number is put on the rows."""
    from fastapi import HTTPException
    from arc import app_api, model_research
    base = {"model": "thinkingmachines/Inkling-2-Mini", "slug": "inkling-2-mini", "errors": {},
            "headroom": {"from": "model_research"},
            "loads": {"rows": [{"users": 16, "ours": {"tok_s_per_gpu": 7000.0, "setting": "s-a"}, "ratio": 0.7},
                               {"users": 1, "ours": None, "ratio": None}], "worst": {"users": 16, "ratio": 0.7}}}
    monkeypatch.setattr(model_research, "research", lambda slug: {**base, "loads": {**base["loads"], "rows": [dict(x) for x in base["loads"]["rows"]]}})
    from arc import research_view as RV
    monkeypatch.setattr(RV, "_research_cache", {})  # computed once per RESEARCH_TTL_S: start from none
    calls = []
    real = RV._research
    monkeypatch.setattr(RV, "_research", lambda slug: calls.append(slug) or real(slug))
    a = app_api.research_view("inkling-2-mini")
    b = app_api.model_research("inkling-2-mini")
    strip = lambda d: {k: v for k, v in d.items() if k not in ("now", "now_t")}  # noqa: E731
    assert strip(a) == strip(b) and a["errors"] == {}
    assert calls == ["inkling-2-mini"]  # the second route reused the first one's computation
    assert a["roofline"]["rows"] and a["headroom"]["step"]["context"] == 227000  # this module's, not the base's
    assert a["loads"]["rows"] == base["loads"]["rows"] and a["loads"]["worst"] == {"users": 16, "ratio": 0.7}
    with pytest.raises(HTTPException) as e:
        app_api.research_view("nope")
    assert e.value.status_code == 404


def _ds_home(monkeypatch, tmp_path, published=()):
    from arc import ledger
    from arc import research_view as RV
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    fb = "fixedbench-deepseek-v4-1-flash-h200x4-test"
    pt = lambda v: [{"conc": 16, "tput_per_gpu": v, "valid": True}]  # noqa: E731
    ledger.append(fb, "benchmark", {"t": "2026-12-03T15:57:31-0800", "kind": "load_done", "engine": "vllm", "conc": 16,
                                    "measured": "measured, partial: ITL, p50s, output tok/s per GPU lost",
                                    "error": "result.json not written: OSError [Errno 28] No space left on device",
                                    "points": pt(26702.1)})
    ledger.append(fb, "benchmark", {"t": "2026-12-03T18:52:47-0800", "kind": "load_done", "engine": "resin", "conc": 16,
                                    "measured": "measured", "named_setting": {"name": "frozen-1203"},
                                    "points": pt(18206.4)})
    for p in published:
        ledger.append(fb, "benchmark", {"t": "2026-12-04T09:30:00-0800", "kind": "reference_published", **p})
    return RV.loads(RV.MODELS["deepseek-v4.1-flash"])


def test_a_reference_whose_files_failed_is_no_reference_on_either_side(monkeypatch, tmp_path):
    from infra.launcher import launch
    got = _ds_home(monkeypatch, tmp_path)
    row = next(r for r in got["rows"] if r["users"] == 16)
    assert row["ours"]["tok_s_per_gpu"] == 18206.4 and row["vllm"] is None and row["reference"] is None
    assert row["ratio"] is None and row["note"] == "no valid reference" and got["worst"] is None
    assert [c for c, r in launch.load_records("vllm", "deepseek-ai/DeepSeek-V4.1-Flash")] == []  # the rule agrees


def test_a_published_reference_is_compared_on_its_own_basis_with_its_source(monkeypatch, tmp_path):
    pubs = [{"engine": "vllm", "users": 16, "tput_per_gpu": 9100.0, "per_user_tok_s": 60.0,
             "basis": "total tok/s/GPU at 60 tok/s/user", "source": "https://inferencex.example/h200/vllm-fp4-c16",
             "date": "2025-11-06", "config": "vLLM FP4 TP4"},
            {"engine": "sglang", "users": 16, "tput_per_gpu": 9800.0, "per_user_tok_s": 61.0,
             "basis": "total tok/s/GPU at 61 tok/s/user", "source": "https://inferencex.example/h200/sglang-fp4-c16",
             "date": "2025-11-09", "config": "SGLang FP4 TP4"}]
    got = _ds_home(monkeypatch, tmp_path, pubs)
    row = next(r for r in got["rows"] if r["users"] == 16)
    ref = row["reference"]
    assert ref["kind"] == "published" and ref["engine"] == "vllm" and ref["source"].startswith("https://")
    assert ref["basis"] == "total tok/s/GPU at 60 tok/s/user" and ref["date"] == "2025-11-06"  # vLLM: the goal's engine
    assert row["ratio"] == round(18206.4 / 9100.0, 3) and len(row["published"]) == 2
    assert got["series"][-1]["worst_ratio"] == row["ratio"]


def test_the_published_reference_is_vllm_on_our_gpu_count_and_never_one_marked_invalid():
    from arc import research_view as RV
    pubs = [{"engine": "sglang", "gpus": 4, "tok_s_per_gpu": 13672.6},
            {"engine": "vllm", "gpus": 8, "tok_s_per_gpu": 13549.6},
            {"engine": "vllm", "gpus": 4, "tok_s_per_gpu": 26463.2}]
    assert RV.pick_published(pubs, 4)["gpus"] == 4 and RV.pick_published(pubs, 4)["engine"] == "vllm"
    assert RV.pick_published(pubs, 1)["tok_s_per_gpu"] == 26463.2  # no vLLM on one GPU: the strongest vLLM
    collapsed = [{"engine": "vllm", "gpus": 4, "tok_s_per_gpu": 10517.5, "valid": False,
                  "invalid_reason": "collapsed: p90 TTFT 732 s"}, {"engine": "vllm", "gpus": 8, "tok_s_per_gpu": 35155.2}]
    assert RV.pick_published(collapsed, 4)["gpus"] == 8
    assert RV.pick_published([collapsed[0]], 4) is None
    assert RV.pick_published([{"engine": "sglang", "gpus": 4, "tok_s_per_gpu": 4291.4}], 4)["engine"] == "sglang"


def test_a_later_record_of_the_same_published_config_corrects_it(monkeypatch, tmp_path):
    base = {"engine": "vllm", "users": 16, "gpus": 4, "config": "vLLM TP4", "basis": "b", "source": "https://x",
            "date": "2025-11-06"}
    got = _ds_home(monkeypatch, tmp_path, [{**base, "tput_per_gpu": 10517.5},
                                           {**base, "tput_per_gpu": 10517.5, "valid": False,
                                            "invalid_reason": "collapsed: p90 TTFT 732 s"},
                                           {**base, "gpus": 8, "config": "vLLM TP8", "tput_per_gpu": 35155.2}])
    row = next(r for r in got["rows"] if r["users"] == 16)
    assert len(row["published"]) == 2 and row["reference"]["gpus"] == 8  # the corrected TP4 record: not a reference
    assert next(p for p in row["published"] if p["gpus"] == 4)["invalid_reason"].startswith("collapsed")


def test_the_roofline_section_lists_bounds_binding_limit_measured_and_gap_for_the_goal_s_sizes(monkeypatch, tmp_path):
    from arc import ledger
    from arc import research_view as RV
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    f = tmp_path / "runs" / "inkling-2-mini-h200x1" / "analysis" / "roofline.json"
    f.parent.mkdir(parents=True)

    def row(phase, size, mem, comp, meas=None, ctx=None):
        b = {"memory": {"value": mem, "inputs": {"distinct_experts_per_layer": 30.3}}, "compute": {"value": comp},
             "network": {"value": 0.0}}
        key = {"users": size} if phase == "decode" else {"tokens": size}
        return {"id": f"1 GPU/{phase}/{size}", "layout": "1 GPU", "phase": phase, **key, **({"context": ctx} if ctx else {}),
                "bounds_ms": b, "bound_ms": max(mem, comp), "binds": "memory" if mem >= comp else "compute",
                "measured_ms": {"value": meas, "mode": "kernel time", "source": "D-b1-1"} if meas else {"value": None},
                "gap_x": round(meas / max(mem, comp), 2) if meas else None, "runs_today": {"can": True}}
    f.write_text(json.dumps({"generated": "2026-12-04T09:25:34-08:00", "hardware": {"gpu": "H200", "count": 1,
                             "quantities": {"hbm_read_tbs": {"value": 4.36, "unit": "TB/s", "label": "measured",
                                                             "source": "KB hw/h200/hbm_read_tbs"}}},
                             "assumptions": ["KV-cache reads are not counted"],
                             "rows": [row("decode", 1, 2.5954, 0.0784, 9.053, 8192), row("decode", 32, 7.8, 2.5),
                                      row("decode", 16, 7.7453, 1.2552, 17.6451), row("prefill", 8192, 7.6, 64.7, 408.0),
                                      row("prefill", 1_000_000, 900.0, 7900.0)]}))
    r = RV.roofline({**RV.MODELS["inkling-2-mini"], "slug": "inkling-2-mini"})
    sizes = [(x["phase"], x["size"]) for x in r["rows"]]
    assert sizes == [("decode", 1), ("decode", 16), ("prefill", 8192)]  # 32 users and 1M tokens are not the goal's
    one = r["rows"][0]
    assert (one["binds"], one["memory_ms"], one["measured_ms"], one["gap_x"], one["context"]) == ("memory", 2.5954, 9.053, 3.49, 8192)
    assert r["rows"][2]["binds"] == "compute" and r["hardware"]["quantities"]["hbm_read_tbs"]["label"] == "measured"
    assert r["assumptions"] and r["sources"][0]["path"].endswith("roofline.json")


def test_the_headroom_floor_and_the_roofline_agree_for_the_same_step(home):
    r, RV = home
    row = next(x for x in r["roofline"]["rows"] if x["phase"] == "decode" and x["context"] == 227000)
    assert r["headroom"]["step"]["context"] == 227000
    assert r["headroom"]["step"]["bytes_floor_ms"] == round(row["memory_ms"], 3)
    assert r["headroom"]["by_cause"][0]["ms"] == round(row["memory_ms"], 3)
    assert r["headroom"]["step"]["bytes_floor_from"] == row["id"] and "KV cache" in r["headroom"]["by_cause"][0]["how"]
