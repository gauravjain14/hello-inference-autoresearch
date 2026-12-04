"""The v0.5 parallelism table: every axis, bounds below every like-for-like measurement, the message model against the
engine's profile, and what the engine can run, with the line that decides it."""
import json
from pathlib import Path

import pytest

from arc.planner import parallelism as P

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def d():
    return P.build(now="2026-12-03T12:30:00-08:00")


def _a(d, model, key):
    return next(a for a in d["analyses"] if model in a["model"] and a["machine"]["key"] == key)


def _row(a, name):
    return next(r for r in a["rows"] if r["name"] == name)


def test_every_axis_the_owner_names_is_in_the_table(d):
    names = {r["name"] for a in d["analyses"] for r in a["rows"]}
    for word in ("TP", "SP", "CP", "DP", "EP", "wide EP", "PP", "deep EP"):
        assert any(word in n for n in names), word
    keys = {a["machine"]["key"] for a in d["analyses"]}
    assert {"h200x4", "h200x72", "gb200x72", "h200x1", "h200x2"} <= keys
    pcie = _a(d, "DeepSeek", "h200x72")
    assert pcie["machine"]["between"] == "network card on PCIe" and pcie["machine"]["domain"] == 8


def test_the_message_model_matches_the_engines_profile():
    """CP4 x EP4, one user: 43 all-reduces (40 layers + 3 draft layers) of 6 rows x 5,120 x 4 bytes, as measured."""
    c = P.nccl_check(P.hardware(P.MACHINES["h200x4"]))
    msgs, m = c["predicted"]["messages"], c["measured"]
    assert c["predicted"]["count"] == 43 == round(m["all_reduce_per_step"])
    assert {x["kind"] for x in msgs} == {"all-reduce"} and msgs[0]["bytes_per_gpu"] == 6 * 5120 * 4
    lo, hi = min(m["ms_per_step_by_rank"]), max(m["ms_per_step_by_rank"])
    assert 0.9 * lo <= c["predicted"]["ms_with_probe_times"] <= 1.1 * hi  # the probe's times, the right count
    assert c["predicted"]["ms_with_in_graph_median"] < lo  # the rest of what was measured is waiting for the slowest GPU
    assert m["overlap_pct"] < 1 and "count" in m["what_was_wrong"]


def test_no_bound_is_above_a_like_for_like_measurement(d):
    """Measured with short contexts (the engine's own step timing), so compared with the short-context rows."""
    ds = _a(d, "DeepSeek", "h200x4")
    cp4 = _row(ds, "CP4 x EP4")
    assert cp4["decode_short"]["1"]["bound_ms"] < 13.4875 and cp4["decode_short"]["16"]["bound_ms"] < 42.3943  # proof B
    assert cp4["prefill"]["100000"]["bound_ms"] < 2525.9 and cp4["prefill"]["1000000"]["bound_ms"] < 32290  # stack.jsonl lines 6, 15
    assert _row(ds, "DP4 x EP4")["decode_short"]["1"]["bound_ms"] < 21.789  # stack.jsonl line 1 (ADP4)
    ink = _a(d, "Inkling", "h200x1")["rows"][0]
    for users, ms in (("1", 8.1268), ("16", 17.6451)):
        assert ink["decode_short"][users]["bound_ms"] < ms  # speed-inkling runs (inkling_measured.json)
    assert ink["prefill"]["8192"]["bound_ms"] < 408.028


def test_the_engine_runs_exactly_the_products_layouts_and_says_why_not_for_the_rest(d):
    ds = _a(d, "DeepSeek", "h200x4")
    assert sorted(r["name"] for r in ds["rows"] if r["runs_today"]["can"]) == ["CP2 x DP2 x EP4", "CP4 x EP4", "DP4 x EP4"]
    tp4 = _row(ds, "TP4 x EP4")["runs_today"]
    assert not tp4["can"] and "attn_tp" in tp4["why"] and tp4["where"].endswith("cuda.py:323")
    sp4 = _row(ds, "SP4 x EP4")["runs_today"]
    assert not sp4["can"] and "copies the cache" in sp4["why"]
    assert all(not r["runs_today"]["can"] for a in d["analyses"] for r in a["rows"] if a["machine"]["gpus"] > a["machine"]["domain"])
    assert all(not r["runs_today"]["can"] and "pipeline" in r["runs_today"]["why"] for a in d["analyses"] for r in a["rows"] if r["split"]["pp"] > 1)
    text = (ROOT / "engine/resin/models/cuda/resin_models_cuda/deepseek_v41/cuda.py").read_text().splitlines()
    assert "attn_tp=False" in text[322]


def test_the_datasheet_is_never_called_measured(d):
    for a in d["analyses"]:
        for k, v in a["hardware"].items():
            if isinstance(v, dict):
                assert (v["label"] == "measured") == bool(v.get("finding_id")), (a["machine"]["key"], k)
        if a["machine"]["gpu"] != "H200":
            assert all(v["label"] != "measured" for v in a["hardware"].values() if isinstance(v, dict))
            assert all(not m["measured_us_each"] for r in a["rows"] for m in r["decode"]["1"]["messages"])


def test_messages_between_machines_are_never_called_measured(d):
    for r in _a(d, "DeepSeek", "h200x72")["rows"]:
        for m in r["decode"]["1"]["messages"]:
            if m["across_machines"]:
                assert m["measured_us_each"] is None and not r["decode"]["1"]["messages_measured"]


def test_more_users_or_a_longer_prompt_never_shortens_a_bound(d):
    for a in d["analyses"]:
        for r in a["rows"]:
            b = [r["decode"][u]["bound_ms"] for u in ("1", "16", "32", "64")]
            p = [r["prefill"][t]["bound_ms"] for t in ("8192", "100000", "1000000")]
            assert b == sorted(b) and p == sorted(p), r["id"]
            assert r["decode_short"]["1"]["bound_ms"] <= r["decode"]["1"]["bound_ms"] + 1e-9


def test_inklings_loop_and_its_cache_are_counted(d):
    w = P.work("thinkingmachines/Inkling-2-Mini")
    assert len(w.visits) == 48 and w.attn.kv_bytes_per_token == 32768
    one = _a(d, "Inkling", "h200x1")["rows"][0]
    # the product's own verdict (the registry, which reads deploy.models' quality gate), never a line kept by hand: the table
    # says what resin_runner says. With lane-v0's gate merged that is "offered" (True); before it, "compiled for B300" (False)
    rr = P._registry_verdict("Inkling-2-Mini", "H200", 1)
    assert one["runs_today"]["can"] is bool(rr["supported"])
    if not rr["supported"]:
        assert rr["reason"] in one["runs_today"]["why"] and one["runs_today"]["where"] == "infra/launcher/registry.py resin_runner"
    assert "models.py:608" not in one["runs_today"]["where"]
    two = [r for r in _a(d, "Inkling", "h200x2")["rows"] if r["name"] == "DP2"][0]
    rr2 = P._registry_verdict("Inkling-2-Mini", "H200", 2)
    assert not two["runs_today"]["can"] and not rr2["supported"] and rr2["reason"] in two["runs_today"]["why"]  # lane-v0: "1 GPU"


def test_a_looped_model_holds_each_stored_layer_once():
    """48 visits, 24 stored layers: the weights a GPU holds are the checkpoint's (20.19 GB fetched), not 35 GB."""
    w = P.work("thinkingmachines/Inkling-2-Mini")
    f = P.fit(w, P.Split(1, 1, 1, 1, 1), P.hardware(P.MACHINES["h200x1"]))
    assert len(w.stored) == 24 and 20.0 < f["weights_gb"] < 20.3


def test_inklings_cache_is_what_the_engine_holds():
    """A local layer keeps window + chunk - 1 tokens (inkling2/cache.py layout()); the drafter keeps its own cache."""
    src = (ROOT / "engine/resin/models/cuda/resin_models_cuda/inkling2/cache.py").read_text()
    assert "+ max(self.prefill_chunk_size, self.draft_width)" in src and "- 1" in src
    c = P.inkling_cache(None)
    assert c["keep_tokens_per_local_layer"] == 1024 + 8192 - 1 and c["per_token"] == 9 * 4096 and c["fixed"] == 42 * 9215 * 4096
    w = P.work("thinkingmachines/Inkling-2-Mini")
    f = P.fit(w, P.Split(1, 1, 1, 1, 1), P.hardware(P.MACHINES["h200x1"]))
    assert abs(f["cache_gb_per_user_at_context"] - (100_000 * 9 * 4096 + 42 * 9215 * 4096) / 1e9) < 1e-3


def test_one_step_is_step_for_decode_and_adds_up_to_a_whole_prompt():
    for model, key, s in (("thinkingmachines/Inkling-2-Mini", "h200x1", P.Split(1, 1, 1, 1, 1)),
                          ("deepseek-ai/DeepSeek-V4.1-Flash", "h200x4", P.Split(1, 4, 1, 4, 1, cp_copy=True))):
        w, mach = P.work(model), P.MACHINES[key]
        hw = P.hardware(mach)
        for users, ctx in ((1, 1000), (16, 100_000), (32, 512)):
            a, b = P.step(w, s, mach, hw, "decode", users, ctx), P.one_step(w, s, mach, hw, users=users, ctx=ctx)
            assert a["bounds_ms"] == b["bounds_ms"], (model, users, ctx)
            for q in ("memory", "compute"):
                assert abs(sum(b["parts_ms"][q].values()) - b["bounds_ms"][q]) < 1e-3
    w, mach = P.work("thinkingmachines/Inkling-2-Mini"), P.MACHINES["h200x1"]
    hw, s, T, C = P.hardware(mach), P.Split(1, 1, 1, 1, 1), 100_000, w.chunk
    chunks = [P.one_step(w, s, mach, hw, rows=min(C, T - k), depth=k, last=k + C >= T) for k in range(0, T, C)]
    whole = P.step(w, s, mach, hw, "prefill", T)["bounds_ms"]
    assert abs(sum(c["bounds_ms"]["compute"] for c in chunks) - whole["compute"]) < 0.01 * whole["compute"]
    assert abs(sum(c["bounds_ms"]["memory"] for c in chunks) - whole["memory"]) < 0.02 * whole["memory"]
    deeper = [c["bound_ms"] for c in chunks[:-1]]
    assert deeper == sorted(deeper)  # a chunk deeper in its prompt never has a smaller bound
    with pytest.raises(ValueError):
        P.one_step(w, s, mach, hw)


def test_the_plan_phase_writes_the_table_and_its_predictions_before_any_measurement():
    src = (ROOT / "arc" / "orchestrator.py").read_text()
    body = src[src.index("    def p_plan(self)"):]
    body = body[: body.index("\n    def ", 10)]
    assert "self.parallelism()" in body
    par = src[src.index("    def parallelism(self)"):src.index("    def p_plan(self)")]
    assert '"parallelism_predicted"' in par and "parallelism.md" in par and "except Exception" in par


def test_the_page_says_where_each_number_is_from(d):
    md = P.markdown(d)
    assert "(measured, hw/h200/hbm_read_tbs)" in md and "(datasheet)" in md and "messages not measured" in md
    assert "My first estimate was 3.2 ms" in md and "43" in md
    json.dumps(d)


def test_every_row_says_whether_it_runs_today_in_the_roofline_schemas_words(d):
    """The same field name as arc.roofline/1, so the app reads both files the same way."""
    for a in d["analyses"]:
        for r in a["rows"]:
            assert set(r["runs_today"]) == {"can", "why", "where"} and isinstance(r["runs_today"]["can"], bool) and r["runs_today"]["why"]
            assert "engine" not in r


def test_the_run_writes_its_own_file_with_the_code_commit():
    src = (ROOT / "arc" / "orchestrator.py").read_text()
    par = src[src.index("    def parallelism(self)"):src.index("    def p_plan(self)")]
    assert 'markdown(d, data="artifacts/parallelism.json")' in par and '"commit": subprocess.run' in par and "cwd=CODE" in par


def test_decode_rows_cover_32_users_at_both_context_lengths(d):
    """frozen-1203's max batch is 32; the profiler's full-batch scenarios read these rows from the run's file."""
    for a in d["analyses"]:
        for r in a["rows"]:
            assert set(r["decode"]) == set(r["decode_short"]) == {"1", "16", "32", "64"}
            for key in ("decode", "decode_short"):
                assert r[key]["16"]["bound_ms"] <= r[key]["32"]["bound_ms"] <= r[key]["64"]["bound_ms"], (r["id"], key)
    cp4 = _row(_a(d, "DeepSeek", "h200x4"), "CP4 x EP4")
    assert cp4["decode_short"]["32"]["bound_ms"] < cp4["decode"]["32"]["bound_ms"]  # 100k tokens of cache to read per user


def test_a_model_the_analysis_cant_read_never_stops_the_plan(monkeypatch):
    """A bare orchestrator (as other tests build one) with a model the planner can't load: an error in the result, no raise."""
    from arc import orchestrator as O
    o = O.Orchestrator.__new__(O.Orchestrator)
    o.spec = type("S", (), {"model": "org/m", "hardware": type("H", (), {"gpu": "H200", "count": 1})()})()
    monkeypatch.setattr(P, "analyse", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    res, text = o.parallelism()
    assert res == {"error": "RuntimeError: offline"} and "could not run" in text
