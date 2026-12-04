"""Deciding what to try and what to skip, from predictions (arc/decide.py). CPU only.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_decide.py
"""
from __future__ import annotations

import pytest

from arc import decide
from arc.planner import steps
from arc.planner.workload import AGENTX


@pytest.fixture(scope="module")
def terms():
    return steps.terms()


def _layouts(terms, current="ADP4", kernels="stack", **kw):
    cur = steps.Layout(current, 4, steps.LAYOUTS[current].groups, steps.LAYOUTS[current].per_request, 2048, kernels, None)
    return decide.layout_candidates(terms, 4, AGENTX.at(16), 16, cur, kernels, **kw)


def test_every_gpu_split_and_every_chunk_is_considered(terms):
    c = _layouts(terms)
    assert {x.layout["name"] for x in c} == {"ADP4", "CP4", "DP2CP2"} and len(c) == 27
    assert all(x.layout["dp_attention"] * x.layout["cp"] == 4 for x in c)


def test_the_thrashing_layout_is_skipped_with_the_numbers_in_the_reason(terms):
    c = _layouts(terms)
    decide.choose(c)
    x = next(y for y in c if y.layout["name"] == "CP4" and y.layout["chunk"] == 8192 and y.layout["checkpoint"] == 8192)
    assert x.decision == "skip" and x.layout["thrash"]
    assert "do not fit in memory" in x.reason and "slower than" in x.reason and "error band" in x.reason


def test_a_layout_predicted_far_worse_is_skipped_and_the_reason_says_how_much_and_how_sure(terms):
    """With the launch kernels and one prompt at a time, a layout that gives a prompt one GPU is about 3x slower."""
    def cand(name, gain, band):
        return decide.Candidate(id=f"layout:{name}", type="layout", title=name, gain_pct=gain, band_pct=band, cost_usd=25,
                                low_pct=(1 + gain / 100) * (100 - band) - 100, high_pct=(1 + gain / 100) * (100 + band) - 100,
                                layout={"name": name, "same_as": None, "thrash": False})
    fast, slow, near = cand("CP4", 50.0, 20.0), cand("ADP4", -50.0, 20.0), cand("DP2CP2", 45.0, 20.0)
    out = decide.choose([slow, near, fast], k=3)
    assert slow.decision == "skip" and "3.0x slower than CP4" in slow.reason and "error band 20%" in slow.reason
    assert fast in out["try"] and near.decision != "skip"  # inside the error band: the model cannot tell them apart


def test_an_unmeasured_layout_is_probed_cheaply_not_trialled(terms):
    out = decide.choose(_layouts(terms, kernels="stack"), k=3)
    unm = [c for c in out["watch"] if c.layout["name"] == "DP2CP2"]
    assert unm and "probe" in unm[0].reason
    assert all(c.cost_usd == decide.PROBE_USD for c in unm)
    assert not any(c.layout["name"] == "DP2CP2" for c in out["try"])


def test_measuring_a_layout_makes_its_prediction_trusted(terms):
    c = _layouts(terms, measured={"DP2CP2"})
    d = next(x for x in c if x.layout["name"] == "DP2CP2" and x.layout["same_as"] is None)
    assert d.trusted


def test_nothing_is_tried_that_gains_nothing_and_an_unmeasured_favourite_waits(terms):
    best = max(_layouts(terms), key=lambda x: x.gain_pct if x.trusted else -1)
    g = best.layout
    cur = steps.Layout(g["name"], 4, g["dp_attention"], g["cp"], g["chunk"], "stack", g["checkpoint"])
    c = decide.layout_candidates(terms, 4, AGENTX.at(16), 16, cur, "stack")
    out = decide.choose(c, k=3)
    assert all(x.gain_pct >= decide.MIN_GAIN_PCT and x.trusted for x in out["try"])
    top = max(c, key=lambda x: x.gain_pct)
    assert top.trusted or top.decision == "watch"


def test_kernel_choices_cover_single_fused_mega_and_split():
    arms = [{"site": "moe", "approach": a, "lost_s_per_h": lost, "odds": o} for a, lost, o in
            (("kernel", 300.0, 0.5), ("fusion", 300.0, 0.33), ("megakernel", 900.0, 0.25), ("split", 300.0, 0.5))]
    c = decide.kernel_candidates(arms, floor_probed=True)
    spots = decide.hot_spots(c)
    assert {x.type for x in c} == {"kernel", "fusion", "megakernel", "split"}
    assert spots[0]["pick"] in ("kernel", "fusion", "megakernel", "split") and len(spots[0]["asked"]) == 4


def test_a_floor_that_was_not_probed_on_this_gpu_is_not_trusted():
    arm = [{"site": "attn", "approach": "kernel", "lost_s_per_h": 500.0, "odds": 0.5}]
    c = decide.kernel_candidates(arm, floor_probed=False)
    decide.choose(c, k=1)
    assert not c[0].trusted and c[0].decision in ("watch", "skip")
    ok = decide.kernel_candidates(arm, floor_probed=True)
    decide.choose(ok, k=1)
    assert ok[0].decision == "try"


def test_structural_causes_become_drafter_scheduling_and_layout_choices():
    props = [{"cause": "tokens_per_step", "lever": "Raise tokens per step", "lost_s_per_h": 400.0, "est_gain_pct": 11.0, "evidence": "e"},
             {"cause": "stall", "lever": "Stop prompt work", "lost_s_per_h": 100.0, "est_gain_pct": 3.0, "evidence": "e"},
             {"cause": "prefetch", "lever": "Stream weights", "lost_s_per_h": None, "est_gain_pct": None, "evidence": "e"}]
    c = decide.structural_candidates(props)
    by = {x.lever: x for x in c}
    assert by["Raise tokens per step"].type == "drafter" and by["Stop prompt work"].type == "scheduling"
    assert by["Stream weights"].type == "layout" and not by["Stream weights"].trusted
    out = decide.choose(c, k=2)
    assert by["Stream weights"].decision == "watch" and "measured" in by["Stream weights"].reason
    assert {x.type for x in out["try"]} == {"drafter", "scheduling"}


def test_the_knowledge_base_moves_the_odds_in_both_directions():
    kb = [{"type": "megakernel", "verdict": "confirmed"}] * 2
    base = decide.odds([])
    assert decide.odds(kb)["megakernel"] > base["megakernel"]
    assert decide.odds([{"type": "fusion", "verdict": "rejected"}] * 3)["fusion"] < base["fusion"]


def test_a_confirmed_finding_in_the_knowledge_base_becomes_history():
    class F:
        kind, effect, levers, id = "lever_result", {"verdict": "confirmed"}, ["Megakernel for the MoE"], "x"
    class G:
        kind, effect, levers, id = "measurement", {"verdict": "confirmed"}, ["Megakernel for the MoE"], "y"
    h = decide.kb_history([F(), G()])
    assert len(h) == 1 and h[0]["verdict"] == "confirmed" and h[0]["type"] == "megakernel"


def test_candidates_do_not_depend_on_the_order_they_are_listed_in(terms):
    import random
    a = decide.choose(_layouts(terms), k=3)
    c = _layouts(terms)
    random.Random(3).shuffle(c)
    b = decide.choose(c, k=3)
    assert {x.id for x in a["try"]} == {x.id for x in b["try"]}
    assert {x.id: x.decision for x in a["try"] + a["skip"] + a["watch"]} == {x.id: x.decision for x in b["try"] + b["skip"] + b["watch"]}


def test_the_budget_is_respected(terms):
    out = decide.choose(_layouts(terms), k=5, budget_usd=30.0)
    assert out["spent"] <= 30.0


def test_the_record_says_everything_in_plain_fields(terms):
    out = decide.choose(_layouts(terms), k=2)
    rec = decide.record(out, round=1)
    for c in rec["try"] + rec["skip"] + rec["watch"]:
        assert c["decision"] and c["reason"] and c["title"] and "why" in c
    assert rec["n_candidates"] == 27
    assert "try:" in decide.summary(out)


# every idea the stack's own lists propose, with the kind of change it is (by hand)
LABELS = {
    "hot-expert replication / EPLB [advisor: expert_imbalance]": ("step", "layout"),
    "Balance routed experts across ranks for each batch (replicate hot experts)": ("sched", "layout"),
    "MXFP4 grouped-GEMM MoE at >=85% HBM bandwidth (kar)": ("kernels", "kernel"),
    "Fused gate+top-k+dispatch+grouped GEMM+combine MoE pipeline (kar)": ("kernels", "fusion"),
    "Persistent decode megakernel with cross-layer weight prefetch": ("step", "megakernel"),
    "Split-KV decode attention tuned for the sliding-window + full layer mix (kar)": ("kernels", "kernel"),
    "FP8 KV cache for full-attention layers (KL-gated)": ("arith", "cache"),
    "Fuse RMSNorm + quant into the GEMM prologue": ("step", "fusion"),
    "Fuse RoPE + KV store; SiLU*mul into the MoE epilogue": ("step", "fusion"),
    "Fused sampling + logprob + top-k kernel": ("step", "fusion"),
    "Remove redundant dequant/quant pairs and copies (arithmetic)": ("arith", "precision"),
    "Full-step CUDA graph incl. sampling; PDL between dependent kernels": ("step", "runtime"),
    "Rust step driver: zero-sync overlap scheduling (runtime rewrite)": ("runtime", "runtime"),
    "One-shot NVLS all-reduce fused with residual + RMSNorm": ("step", "fusion"),
    "Chunked-prefill sizing at the compute ridge; prefill/decode interference control": ("sched", "scheduling"),
    "smaller prefill chunks at the compute ridge; decode priority": ("sched", "scheduling"),
    "Prefix-aware admission and a host KV tier for long agentic contexts": ("sched", "cache"),
    "anti-thrash admission + host KV tier for agentic sessions": ("sched", "cache"),
    "Raise the tokens each decode step yields (longer or tree verification, drafter blocks)": ("specdec", "drafter"),
}


@pytest.mark.parametrize("lever", LABELS)
def test_each_idea_gets_the_right_kind_of_change(lever):
    from arc import kernel_groups as kg
    lane, want = LABELS[lever]
    assert kg.approach_of({"lever": lever, "lane": lane}) == want


def test_the_chart_agrees_that_moving_experts_is_a_layout_change():
    from arc import inflections
    assert inflections.classify("hot-expert replication / EPLB [advisor: expert_imbalance]", lane="step") == ("layout", True)
    assert inflections.classify("Fused gate+top-k MoE pipeline", lane="kernels") == ("fusion", True)
