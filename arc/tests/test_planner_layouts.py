"""The planner against what was measured on 4x H200 with DeepSeek-V4.1-Flash (arc/planner/fixtures/measured_layouts.json).

The tolerances are in that file. They were written before the first fit. CPU only.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_planner_layouts.py
"""
from __future__ import annotations

import math

import pytest

from arc.planner import calibrate, cost, hardware, model, steps
from arc.planner.config import Config, Side

TRUTH = steps.truth()
TABLE = steps.validate()


@pytest.mark.parametrize("row", TABLE, ids=lambda r: r["what"])
def test_every_measured_number_is_inside_its_tolerance(row):
    assert row["ok"], row


def test_the_fit_sees_only_the_rows_marked_fit():
    fit = [r for r in TRUTH["prompts"] if r["role"] == "fit"]
    assert len(fit) == 3 and {r["role"] for r in TRUTH["prompts"]} == {"fit", "held_out", "feature", "was_blind"}
    assert steps.terms().n_fit == 3
    changed = {**TRUTH, "prompts": [{**r, "measured_s": r["measured_s"] * (1 if r["role"] == "fit" else 9)}
                                    for r in TRUTH["prompts"]],
               "decode": [{**r, "measured_ms": r["measured_ms"] * (1 if r["role"] == "fit" else 9)}
                          for r in TRUTH["decode"]]}
    assert steps.terms(changed) == steps.terms()  # rows it must not learn from change nothing


@pytest.mark.parametrize("n", [1, 4])
def test_the_order_of_the_layouts_is_right_wherever_the_gap_is_clear(n):
    t, gap = steps.terms(), TRUTH["tolerances"]["order_gap_x"]
    rows = [r for r in TRUTH["prompts"] if r["n"] == n]
    checked = 0
    for a in rows:
        for b in rows:
            if b["measured_s"] / a["measured_s"] >= gap:
                pa, pb = (steps.prompt_s(t, steps._prompt_layout(r), r["tokens"], n) for r in (a, b))
                assert pa < pb, (a, b)
                checked += 1
    assert checked >= 3


def test_agentx_order_and_the_cache_thrash_are_predicted():
    rows = {r["what"]: r for r in TABLE if "AgentX" in r["what"]}
    adp, cp = rows["AgentX 16 users: ADP4, chunk 2,048, lc kernels"], rows["AgentX 16 users: CP4, chunk 8,192, stack kernels"]
    assert adp["predicted"] > 1.3 * cp["predicted"]
    assert cp["thrash_predicted"] and not adp["thrash_predicted"]


def test_thrash_comes_from_the_chunk_and_the_saved_points_not_from_the_layout_alone():
    t = steps.terms()
    v1 = steps.c16(t, steps.layout("CP4", 8192, "stack", 8192, 4096, 4))
    v2 = steps.c16(t, steps.layout("CP4", 4096, "stack", 131072, 4096, 4))
    assert v1.cache.thrash and not v2.cache.thrash
    assert v1.cache.footprint_mb > 8 * v2.cache.footprint_mb
    assert steps.layout("CP4").cache_copies == 1 and steps.layout("ADP4").cache_copies == 4


def test_one_long_prompt_no_longer_costs_the_same_on_every_layout():
    """The owner's complaint: about 44 s for one 645k-token prompt whatever the layout."""
    m, hw, c = model.from_fixture("DeepSeek-V4.1-Flash"), hardware.get("H200"), calibrate.load()
    adp, cp = Side(tp=4, ep=4, dp_attention=True), Side(tp=4, ep=4, cp=4)
    one = {k: cost.request_prefill_s(m, hw, s, 645_000, 645_000, c, "vllm") for k, s in (("adp", adp), ("cp", cp))}
    assert one["adp"] > 1.5 * one["cp"]
    t = steps.terms()
    assert steps.prompt_s(t, steps.layout("ADP4"), 645_000) > 1.8 * steps.prompt_s(t, steps.layout("CP4"), 645_000)
    # four prompts at once: the engine's capacity is not lower on a data-parallel layout
    assert steps.prompt_s(t, steps.layout("ADP4"), 100_008, 4) < 0.6 * steps.prompt_s(t, steps.layout("CP4"), 100_008, 4)


def test_a_layout_knows_which_gpus_one_request_uses():
    assert Side(tp=4, ep=4, dp_attention=True).request_gpus == 1
    assert Side(tp=4, ep=4, dp_attention=True, cp=2).request_gpus == 2
    assert Side(tp=4, ep=4, cp=4).request_gpus == 4 and Side(tp=4).request_gpus == 4
    assert Side(tp=4, ep=4, cp=4).label() == "CP4+EP4"


def test_context_parallel_is_a_layout_the_engine_job_can_run():
    from arc.planner import api
    from infra.launcher import layout
    cfg = Config(gpu="H200", decode=Side(tp=4, ep=4, cp=4))
    pools = api._pools(cfg)
    assert layout.why_not(pools) is None
    topo = layout.topology({"chosen": "x", "pools": pools}, {}, 4)
    assert (topo["cp"], topo["attn_dp"], topo["attn_tp"], topo["ep"]) == (4, 1, 1, 4)
    topo = layout.topology({"chosen": "x", "pools": api._pools(
        Config(gpu="H200", decode=Side(tp=4, ep=4, dp_attention=True, cp=2)))}, {}, 4)
    assert (topo["cp"], topo["attn_dp"]) == (2, 2)


def test_more_saved_points_and_bigger_chunks_cost_memory_in_the_planner_too():
    m, hw, c = model.from_fixture("DeepSeek-V4.1-Flash"), hardware.get("H200"), calibrate.load()
    side = Side(tp=4, ep=4, cp=4)
    fit = lambda **kw: cost.memory(m, hw, side, Config(gpu="H200", decode=side, host_tables=True, **kw), 150_000, c).kv_seqs_at_ctx  # noqa: E731
    assert fit() > fit(chunk=8192) > fit(chunk=8192, checkpoint=8192)
    assert fit(chunk=8192, checkpoint=8192) < 16 < fit(chunk=4096, checkpoint=131072)


def test_a_prediction_says_when_it_is_too_uncertain_to_trust():
    known, why = steps.doubt(steps.layout("CP4", 4096, "stack"))
    assert known <= steps.TRUST_PCT and not why
    for g in (steps.layout("TP4"), steps.layout("DP2CP2", 4096, "stack"), steps.layout("CP4", 4096, "never-run")):
        b, why = steps.doubt(g)
        assert b > steps.TRUST_PCT and why
    far, why = steps.doubt(steps.layout("CP4", 65536, "stack"))
    assert far > steps.TRUST_PCT and "outside" in why[0]


def test_the_band_covers_the_errors_it_was_made_from():
    t = steps.terms()
    unseen = [r for r in TRUTH["prompts"] if r["role"] != "fit"]
    errs = [abs(steps.prompt_s(t, steps._prompt_layout(r), r["tokens"], r["n"]) / r["measured_s"] - 1) * 100 for r in unseen]
    assert max(errs) <= steps.band() and math.isfinite(steps.band())


def test_the_log_of_frozen_predictions_is_honest_about_its_own_numbers():
    import json
    log = json.loads((steps.TRUTH.parent / "prediction_log.json").read_text())
    for e in log["entries"]:
        if e["measured"] is None:
            assert e["result"] == "open"
            continue
        err = 100 * (e["predicted"] / e["measured"] - 1)
        assert abs(err - e["error_pct"]) < 0.06
        assert e["result"] == ("hit" if abs(err) <= e["band_pct"] else "miss")
    n = {k: sum(e["result"] == k for e in log["entries"]) for k in ("hit", "miss", "open")}
    assert log["score"].startswith(f"{n['hit']} hit, {n['miss']} miss, {n['open']} open")
