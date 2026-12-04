"""CPU tests for the common-position decode-path rule (infra/h200/decode_common.py) and its gate wiring."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import decode_common  # noqa: E402
from decode_common import MIN_POSITIONS, MIN_ROWS, compare, gate_check, shared_window  # noqa: E402

K = 8  # top-k width


def _norm(logits):
    return logits - np.log(np.exp(logits).sum(-1, keepdims=True)) - 0.01  # leave a small tail


def _row(path, top_ids, top_lps, n_prompt=50):
    return {"ids": np.asarray(path), "top_ids": top_ids, "top_lps": top_lps, "n_prompt": np.asarray(n_prompt)}


def _runs(rows=20, length=40, after_scale=0.05, before_scale=0.05, after_agree=None, before_agree=None, seed=0,
          spread=0.0):
    """vLLM-like reference rows and two engines whose logprobs are the reference plus Gaussian noise. KL grows
    roughly with scale**2. `spread` gives each row its own noise level (lognormal), as real rows differ."""
    rng = np.random.default_rng(seed)
    ref, after, before = {}, {}, {}
    for i in range(rows):
        top_ids = np.tile(np.arange(K), (length, 1))
        lps = _norm(-np.arange(K, dtype=np.float64) * 1.5 + rng.normal(0, 0.3, (length, K)))
        path = np.arange(length) + 100 + 1000 * i  # distinct continuations: independent rows
        ref[i] = _row(path, top_ids, lps)
        row_scale = float(np.exp(rng.normal(0, spread))) if spread else 1.0
        a_path, b_path = path.copy(), path.copy()
        if after_agree is not None:
            a_path[after_agree:] = -1
        if before_agree is not None:
            b_path[before_agree:] = -1
        after[i] = _row(a_path, top_ids, _norm(lps + rng.normal(0, after_scale * row_scale, lps.shape)))
        before[i] = _row(b_path, top_ids, _norm(lps + rng.normal(0, before_scale * row_scale, lps.shape)))
    return ref, after, before


def test_shared_window_includes_the_first_differing_token():
    r = _row([1, 2, 3, 4], np.zeros((4, K), int), np.zeros((4, K)))
    assert shared_window(r, _row([1, 2, 9, 9], r["top_ids"], r["top_lps"])) == 3
    assert shared_window(r, _row([1, 2, 3, 4], r["top_ids"], r["top_lps"])) == 4


def test_deterministic():
    runs = _runs(seed=7, after_scale=0.06)
    assert compare(*runs) == compare(*runs)


def test_same_quality_passes():
    out = compare(*_runs())
    assert out["verdict"] == "pass" and out["common_positions"] == 800 and out["rows_with_min_positions"] == 20


def test_clear_regression_fails():
    out = compare(*_runs(after_scale=0.15, before_scale=0.05))
    assert out["verdict"] == "fail" and out["ratio"] > 1.10 and out["ratio_ci95"][0] > 1.0


def test_realistic_regression_at_the_new_row_count():
    """+20% KL (noise x sqrt(1.2)) with row-to-row spread, at 60 rows (19 today + the 40+ new short rows): the rule
    must catch it on most draws and rarely alarm on equal quality. Measured over seeds, not one chosen draw."""
    caught = sum(compare(*_runs(rows=60, after_scale=0.05 * 1.2 ** 0.5, spread=0.6, seed=s))["verdict"] == "fail"
                 for s in range(20))
    alarms = sum(compare(*_runs(rows=60, spread=0.6, seed=100 + s))["verdict"] == "fail" for s in range(20))
    assert caught >= 16, f"caught {caught}/20"
    assert alarms <= 2, f"false alarms {alarms}/20"


def test_large_regression_with_few_rows_fails_rather_than_inconclusive():
    out = compare(*_runs(rows=5, after_scale=0.5, before_scale=0.05))
    assert out["rows"] < MIN_ROWS and out["verdict"] == "fail"


def test_too_few_rows_or_positions_is_inconclusive_and_blocks_without_override():
    out = compare(*_runs(rows=5))
    assert out["verdict"] == "inconclusive" and out["common_positions"] < MIN_POSITIONS
    assert gate_check(out)["pass"] is False
    assert gate_check(out, override="owner: accepted after manual review")["pass"] is True


def test_row_minimum_applies_even_with_enough_positions():
    out = compare(*_runs(rows=10, length=60))  # 600 positions but 10 rows
    assert out["common_positions"] >= MIN_POSITIONS and out["rows_with_min_positions"] < MIN_ROWS
    assert out["verdict"] == "inconclusive" and not gate_check(out)["pass"]


def test_missing_rows_block():
    ref, after, before = _runs()
    del after[3]
    out = compare(ref, after, before)
    assert out["verdict"] == "missing rows" and out["missing_rows"]["after"] == [3]
    assert not gate_check(out, override="an override does not cover missing rows")["pass"]


def test_rows_beyond_the_prompt_cap_are_not_expected():
    ref, after, before = _runs()
    ref[99] = _row(np.arange(40) + 100, ref[0]["top_ids"], ref[0]["top_lps"], n_prompt=30_000)
    assert compare(ref, after, before)["verdict"] == "pass"


def test_early_divergence_fails():
    """The reviewer's probe: the candidate leaves vLLM's path at token 3 on every row. Its common positions shrink
    below the minimum, but diverging earlier is itself the regression."""
    out = compare(*_runs(after_agree=3))
    assert out["verdict"] == "fail" and any(r.startswith("early divergence") for r in out["reasons"])


def test_longer_agreement_alone_does_not_fail():
    """The selection effect the rule removes: equal quality, but `after` agrees with vLLM for longer and its later
    positions are much noisier. Only the common positions are compared."""
    ref, after, before = _runs(before_agree=20)
    for i in after:
        noisy = ref[i]["top_lps"][25:] + np.random.default_rng(i).normal(0, 1.0, ref[i]["top_lps"][25:].shape)
        after[i]["top_lps"][25:] = _norm(noisy)
    out = compare(ref, after, before)
    assert out["common_positions"] == 20 * 21 and out["verdict"] == "pass"


def test_anchor_tolerance_is_separate():
    runs = _runs(after_scale=0.05 * 1.18 ** 0.5, rows=60, spread=0.3, seed=3)
    per_gate, anchor = compare(*runs), compare(*runs, tol=decode_common.ANCHOR_TOL)
    assert per_gate["ratio_ci95"] == anchor["ratio_ci95"] and anchor["tol"] == 1.25
    for out, tol in ((per_gate, 1.10), (anchor, 1.25)):
        assert (out["verdict"] == "fail") == (out["ratio"] > tol and out["ratio_ci95"][0] > 1.0)


def test_zero_kl_denominator_is_guarded():
    ref, after, before = _runs()
    for i in ref:  # both engines reproduce the reference exactly: zero KL everywhere
        after[i]["top_lps"] = ref[i]["top_lps"].copy()
        before[i]["top_lps"] = ref[i]["top_lps"].copy()
    assert compare(ref, after, before)["verdict"] == "pass"
    after[0]["top_lps"] = ref[0]["top_lps"].copy()
    after[0]["top_lps"][:, :2] = after[0]["top_lps"][:, [1, 0]]  # swap the top two probabilities on one row
    out = compare(ref, after, before)
    assert out["verdict"] == "fail" and out["ratio"] == float("inf")


def test_divergence_confined_to_the_longest_rows_fails():
    """The reviewer's probe: the candidate diverges at token 1 on the 3 rows with the longest windows only. The
    bootstrap leaves those rows out often enough that the window interval's upper bound sits at 1.0, so the
    interval rule alone cannot fire; the hard floor on the window ratio does."""
    ref, after, before = _runs(rows=20, length=128)
    for i in range(20):  # most rows: both engines leave vLLM's path at token 10
        for run in (after, before):
            run[i]["ids"] = run[i]["ids"].copy()
            run[i]["ids"][10:] = -1
    for i in (0, 1, 2):  # three long rows: the accepted engine agrees for all 128 tokens, the candidate for 1
        before[i]["ids"] = ref[i]["ids"].copy()
        after[i]["ids"] = ref[i]["ids"].copy()
        after[i]["ids"][1:] = -1
    out = compare(ref, after, before)
    assert out["window_ratio"] < 0.7 and out["verdict"] == "fail"
    assert any(r.startswith("early divergence") for r in out["reasons"])


def test_window_ratio_floor():
    ref, after, before = _runs(rows=20, length=40, after_agree=25)  # every row: 26 of 40 positions, ratio 0.65
    out = compare(ref, after, before)
    assert out["window_ratio"] < 0.7 and out["verdict"] == "fail"


def test_duplicate_reference_rows_form_one_unit():
    ref, after, before = _runs(rows=16)
    ref[15]["ids"] = ref[14]["ids"].copy()  # a thinking on/off pair with the same continuation
    ref[15]["ids"][-5:] += 1                 # 35 of 40 positions agree (88%)
    after[15]["ids"], before[15]["ids"] = ref[15]["ids"].copy(), ref[15]["ids"].copy()
    out = compare(ref, after, before)
    assert out["independent_rows"] == 15 and out["merged_units"] == [[14, 15]]


def _prompt_runs(rows=17, length=60, after_scale=0.05, before_scale=0.05, seed=0):
    """vLLM prompt-scoring rows (lps on its own top-k) and our scoring of them (tgt_lps on the same ids)."""
    rng = np.random.default_rng(seed)
    ref, after, before = {}, {}, {}
    for i in range(rows):
        lps = _norm(-np.arange(K, dtype=np.float64) * 1.5 + rng.normal(0, 0.3, (length, K)))
        ref[i] = {"lps": lps, "n_prompt": np.asarray(length)}
        after[i] = {"tgt_lps": _norm(lps + rng.normal(0, after_scale, lps.shape))}
        before[i] = {"tgt_lps": _norm(lps + rng.normal(0, before_scale, lps.shape))}
    return ref, after, before


def test_fixed_position_row_regression_fails():
    from decode_common import fixed_position_check
    ref, after, before = _prompt_runs()
    lps = after[4]["tgt_lps"].copy()
    lps[33] = lps[33][::-1]  # one position of one row: the distribution reversed (the chat02 signature)
    after[4]["tgt_lps"] = lps
    out = fixed_position_check(ref, after, before)
    assert out["verdict"] == "fail" and out["reasons"][0].startswith("row regression on row 4")


def test_fixed_position_equal_quality_passes():
    from decode_common import fixed_position_check
    out = fixed_position_check(*_prompt_runs(after_scale=0.06))
    assert out["verdict"] == "pass" and out["max_row_ratio"] < 3


def test_fixed_position_spike_in_a_long_row_is_information_only():
    from decode_common import fixed_position_check
    ref, after, before = _prompt_runs(length=3000)
    lps = after[0]["tgt_lps"].copy()
    lps[1500] = lps[1500][::-1]  # one spike in 3,000 positions (a long row): the row mean barely moves
    after[0]["tgt_lps"] = lps
    out = fixed_position_check(ref, after, before)
    assert out["verdict"] == "pass" and out["position_spikes_info"] == 1


def test_fixed_position_missing_rows_block():
    from decode_common import fixed_position_check
    ref, after, before = _prompt_runs()
    del before[2]
    out = fixed_position_check(ref, after, before)
    assert out["verdict"] == "missing rows" and out["missing_rows"]["before"] == [2]


def test_fixed_position_spike_on_a_short_row_fails_even_if_the_row_mean_holds():
    from decode_common import fixed_position_check
    ref, after, before = _prompt_runs(length=1500)
    lps = after[3]["tgt_lps"].copy()
    lps[700] = lps[700][::-1]
    after[3]["tgt_lps"] = lps
    out = fixed_position_check(ref, after, before)
    row3 = next(r for r in out["worst_rows"] if r["row"] == 3)
    assert row3["after_mean"] - row3["before_mean"] < 0.02  # the row rule alone would pass (below its floor)
    assert out["verdict"] == "fail" and any(r.startswith("position regression on short rows") for r in out["reasons"])


def test_fixed_position_rule_is_per_row_not_per_unit():
    """An on/off pair is one unit for the bootstrap, but a fault in one of the two rows must still fail."""
    from decode_common import fixed_position_check
    ref, after, before = _prompt_runs(rows=4, length=60)
    gen = {i: {"ids": np.arange(40) + 1000 * i, "n_prompt": np.asarray(60)} for i in range(4)}
    gen[1]["ids"] = gen[0]["ids"].copy()  # rows 0 and 1 share their continuation: one unit
    after[1]["tgt_lps"] = _norm(ref[1]["lps"] + np.random.default_rng(9).normal(0, 0.45, ref[1]["lps"].shape))
    out = fixed_position_check(ref, after, before, units_from=gen)
    assert out["units"] == 3 and out["verdict"] == "fail"
    assert any(r.startswith("row regression on row 1") for r in out["reasons"])


def test_fixed_position_absolute_floor():
    from decode_common import ROW_KL_ABS, fixed_position_check
    assert ROW_KL_ABS == 0.02
    ref, after, before = _prompt_runs(after_scale=0.05 * 2.2, before_scale=0.05)  # ~4.8x on rows with mean ~0.004
    out = fixed_position_check(ref, after, before)
    rises = [r["after_mean"] - r["before_mean"] for r in out["worst_rows"]]
    assert out["max_row_ratio"] > 3 and (out["verdict"] == "fail") == any(d >= 0.02 for d in rises)


def test_fixed_position_row_without_finite_positions_blocks():
    from decode_common import fixed_position_check
    ref, after, before = _prompt_runs()
    ref[5]["lps"] = np.full_like(ref[5]["lps"], -np.inf)  # vLLM scored nothing on this row
    out = fixed_position_check(ref, after, before)
    assert out["verdict"] == "inconclusive" and "rows without finite positions: [5]" in out["reasons"]
