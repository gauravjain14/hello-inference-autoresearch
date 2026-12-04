"""The closed loop over layouts on a mock engine: predict, pick, try, measure, write down the miss, re-fit, choose again.
The engine's true speed is planted, and the loop only sees what it measures. CPU only.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_decide_loop.py
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from arc import decide, decide_loop as L
from arc.planner import steps
from arc.planner.workload import AGENTX

T = steps.terms()
SHAPE = AGENTX.at(16)
OPTIONS = L._one_per_layout(decide.all_layouts(4))


def run(prior, true, current="ADP4", noise=0.02, **kw):
    log = []
    eng = L.MockEngine(true, SHAPE, 16, noise=noise, agentx_x=kw.pop("agentx_x", 1.0), slow=kw.pop("slow", None))
    loop = L.LayoutLoop(prior, 4, SHAPE, 16, steps.layout(current), eng, emit=lambda k, **r: log.append((k, r)), **kw)
    return loop.run(), log, eng


def best(eng):
    return max(OPTIONS, key=eng.truth)


def of(log, kind):
    return [r for k, r in log if k == kind]


def test_a_right_model_finds_the_best_layout_and_stops_early():
    out, log, eng = run(T, T)
    assert out["best"] == decide.layout_key(best(eng))
    assert len(out["tries"]) <= 4  # 12 layouts: most are skipped, and the reasons are on record
    assert out["why_stopped"] == "no untried layout is worth a trial"
    assert len(of(log, "choice")[-1]["skipped"]) >= 6


def test_the_first_prediction_is_wrong_and_the_loop_recovers():
    """Planted: splitting a prompt over GPUs costs 250 ms per step that the model knows nothing about."""
    out, log, eng = run(T, replace(T, split_ms=250.0))
    first = of(log, "miss")[1]
    assert not first["inside_band"] and first["err_pct"] > 20  # the first pick was a split layout, far off
    assert out["best"] == decide.layout_key(best(eng))
    assert out["best_tok_s_gpu"] > 1.15 * out["now_tok_s_gpu"]


def test_a_skipped_layout_is_revisited_when_the_model_changes_its_mind_and_can_win():
    """Planted: the model believes prompt rows are expensive and starting programs is free. The truth is the reverse."""
    prior, true = replace(T, launch_ms=8.0, attn_us=260.0), replace(T, launch_ms=300.0, attn_us=8.0)
    out, log, eng = run(prior, true, current="CP4")
    winner = decide.layout_key(best(eng))
    choices = of(log, "choice")
    assert winner in choices[0]["skipped"] and "slower than" in choices[0]["skipped"][winner]  # left out at first
    assert any(winner in c["revisited"] for c in choices[1:])  # and back after the re-fit
    assert out["best"] == winner and out["best_tok_s_gpu"] > 2 * out["now_tok_s_gpu"]


def test_a_layout_predicted_far_worse_is_never_tried():
    out, log, eng = run(T, T)
    worst = min(OPTIONS, key=eng.truth)
    assert decide.layout_key(worst) not in eng.calls
    assert "slower than" in of(log, "choice")[-1]["skipped"][decide.layout_key(worst)]


def test_a_thrashing_layout_is_skipped_and_the_reason_says_memory():
    out, log, eng = run(T, T)
    skips = of(log, "choice")[0]["skipped"]
    thrash = [k for k in skips if k.startswith("CP4") and k.endswith("8192-8192")]
    assert thrash and "do not fit in memory" in skips[thrash[0]]


def test_every_miss_is_written_down_with_both_numbers_and_the_refitted_terms():
    _, log, _ = run(T, replace(T, split_ms=250.0))
    for r in of(log, "miss"):
        assert r["predicted"] > 0 and r["measured"] > 0 and "err_pct" in r and r["terms"]["launch_ms"] > 0
    assert len(of(log, "miss")) == len(of(log, "try"))


def test_a_miss_outside_the_band_widens_the_band():
    _, log, _ = run(T, replace(T, split_ms=250.0))
    m = of(log, "miss")
    i = next(i for i, r in enumerate(m) if i and not r["inside_band"])
    assert m[i + 1]["band_pct"] >= 0.45 * abs(m[i]["err_pct"])


def test_refitting_learns_the_planted_cost():
    _, log, _ = run(T, replace(T, split_ms=250.0), noise=0.0)
    assert of(log, "miss")[-1]["terms"]["split_ms"] > 100


@pytest.mark.parametrize("seed", range(12))
def test_it_finds_a_layout_within_5_percent_of_the_best_on_random_engines(seed):
    """Engines with random true costs. The loop starts from the same belief every time."""
    import random
    r = random.Random(seed)
    true = replace(T, launch_ms=r.uniform(10, 350), attn_us=r.uniform(5, 200), moe_us=r.uniform(2, 60),
                   split_ms=r.choice([0, 0, r.uniform(0, 300)]), decode0_ms=r.uniform(8, 40))
    out, log, eng = run(T, true, agentx_x=r.uniform(0.6, 1.2))
    got = eng.truth(next(g for g in OPTIONS if decide.layout_key(g) == out["best"]))
    assert got >= 0.95 * eng.truth(best(eng)), (seed, out["best"], decide.layout_key(best(eng)))


def test_the_budget_and_the_number_of_tries_hold():
    out, _, eng = run(T, replace(T, split_ms=250.0), budget_usd=60.0)
    assert out["usd"] <= 60 and "budget" in out["why_stopped"]
    out, _, eng = run(T, replace(T, split_ms=250.0), max_tries=1)
    assert len(eng.calls) == 2  # what runs now, and one try


def test_the_layout_running_now_is_measured_first():
    _, _, eng = run(T, T, current="CP4")
    assert eng.calls[0] == "CP4-chunk2048-end"


def test_the_same_engine_gives_the_same_decisions_twice():
    a, la, _ = run(T, replace(T, split_ms=250.0))
    b, lb, _ = run(T, replace(T, split_ms=250.0))
    assert a == b and [r["summary"] for _, r in la] == [r["summary"] for _, r in lb]


@pytest.mark.parametrize("seed", range(10))
def test_it_recovers_when_the_truth_is_outside_the_models_form(seed):
    """Each layout is slower by a random factor (up to 2x) that no term of the model can express."""
    import random
    r = random.Random(100 + seed)
    slow = {n: r.uniform(1.0, 2.0) for n in ("ADP4", "CP4", "DP2CP2")}
    true = replace(T, launch_ms=r.uniform(10, 350), attn_us=r.uniform(5, 200), moe_us=r.uniform(2, 60),
                   decode0_ms=r.uniform(8, 40))
    out, _, eng = run(T, true, slow=slow, agentx_x=r.uniform(0.6, 1.2))
    got = eng.truth(next(g for g in OPTIONS if decide.layout_key(g) == out["best"]))
    assert got >= 0.95 * eng.truth(best(eng))


def test_the_records_hold_plain_values_a_ledger_can_store():
    import json
    out, log, _ = run(T, replace(T, split_ms=250.0))
    for _, r in log:
        assert json.loads(json.dumps(r)) == json.loads(json.dumps(r, default=str))  # nothing needed turning into text
    json.dumps(out)
    assert all(isinstance(r["inside_band"], bool) for r in of(log, "miss"))
