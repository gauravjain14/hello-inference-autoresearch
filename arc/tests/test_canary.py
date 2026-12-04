"""The canary's design (infra/launcher/canary.py): routing by key, its preconditions, the stated test and the step
decisions, on made-up meter records."""
from __future__ import annotations

import hashlib
import random

import pytest

from infra.launcher import canary as C


def hashes(n, seed=1):
    rnd = random.Random(seed)
    return [hashlib.sha256(str(rnd.random()).encode()).hexdigest() for _ in range(n)]


def test_routing_is_by_key_steady_as_the_share_grows_and_new_per_canary():
    hs = hashes(20000)
    at = {s: {h for h in hs if C.to_canary(h, s, "salt-1")} for s in (0.0, 0.05, 0.25, 0.5)}
    assert at[0.0] == set() and at[0.05] <= at[0.25] <= at[0.5]  # raising the share only adds keys
    assert 0.23 < len(at[0.25]) / len(hs) < 0.27 and 0.04 < len(at[0.05]) / len(hs) < 0.06
    other = {h for h in hs if C.to_canary(h, 0.25, "salt-2")}
    assert len(other & at[0.25]) / len(at[0.25]) < 0.4  # another canary's salt picks other keys first
    assert all(0.0 <= C.bucket(h, "s") < 1.0 for h in hs[:100]) and C.bucket(hs[0], "s") == C.bucket(hs[0], "s")


def test_a_canary_is_refused_for_the_private_endpoint_and_without_a_spare_gpu():
    assert "private" in C.preconditions(public=False, spare_gpu=True, swappable=True, suite_ok=True)
    assert "spare GPU" in C.preconditions(public=True, spare_gpu=False, swappable=True, suite_ok=True)
    assert "launch rule" in C.preconditions(public=True, spare_gpu=True, swappable=False, suite_ok=True)
    assert "suite" in C.preconditions(public=True, spare_gpu=True, swappable=True, suite_ok=False)
    assert C.preconditions(public=True, spare_gpu=True, swappable=True, suite_ok=True) is None


def test_the_tests_agree_with_scipy():
    st = pytest.importorskip("scipy.stats")
    rnd = random.Random(3)
    a = [round(rnd.gauss(0.10, 0.02), 3) for _ in range(300)]
    b = [round(rnd.gauss(0.11, 0.02), 3) for _ in range(250)]  # rounded: ties
    ours = C.mann_whitney_greater(a, b)
    ref = st.mannwhitneyu(b, a, alternative="greater", method="asymptotic", use_continuity=True)
    assert ours["u"] == pytest.approx(ref.statistic) and ours["p"] == pytest.approx(ref.pvalue, rel=1e-6)
    z = C.two_proportion(10, 1000, 30, 1000)
    assert z["p"] == pytest.approx(st.norm.sf(z["z"]), rel=1e-9) and z["p"] < 0.01


def recs(n, ttft, itl, errors=0, seed=0, extra_4xx=0, keys=50, empty=0.0, length_share=0.05, out_tokens=300):
    rnd = random.Random(seed)
    out = [{"status": 200, "key_id": f"k{i % keys}", "first_token_s": max(0.001, rnd.gauss(ttft, ttft * 0.15)),
            "itl_p50_s": max(0.0005, rnd.gauss(itl, itl * 0.1)), "empty_answer": rnd.random() < empty,
            "finish_reason": "length" if rnd.random() < length_share else "stop",
            "output_tokens": max(1, int(rnd.gauss(out_tokens, out_tokens * 0.3)))} for i in range(n - errors)]
    out += [{"status": 502, "key_id": f"k{i % keys}", "first_token_s": None, "itl_p50_s": None} for i in range(errors)]
    out += [{"status": 429, "key_id": "k0", "limited": "requests_per_minute"} for _ in range(extra_4xx)]
    return out


def test_a_canary_like_the_current_one_advances_then_promotes():
    cmp = C.compare(recs(400, 0.031, 0.0085, seed=1), recs(300, 0.031, 0.0085, seed=2), window_s=20 * 60)
    assert cmp["verdict"] == "ok" and not any(m["regression"] for m in cmp["metrics"].values())
    assert C.decide(0, cmp, 20 * 60) == "advance" and C.decide(len(C.POLICY["steps"]) - 1, cmp, 20 * 60) == "promote"


def test_a_slower_canary_is_rolled_back_at_once_even_before_the_window():
    cmp = C.compare(recs(120, 0.031, 0.0085, seed=1), recs(60, 0.031 * 1.3, 0.0085, seed=2), window_s=120)
    assert cmp["metrics"]["ttft"]["regression"] and cmp["verdict"] == "regression"
    assert C.decide(0, cmp, 120) == "rollback"


def test_a_small_slowdown_within_the_tolerance_is_not_a_regression():
    cmp = C.compare(recs(3000, 0.031, 0.0085, seed=1), recs(3000, 0.031 * 1.05, 0.0085, seed=2), window_s=3600)
    assert cmp["metrics"]["ttft"]["p"] < 0.01 and not cmp["metrics"]["ttft"]["regression"] and cmp["verdict"] == "ok"


def test_errors_count_only_when_more_and_by_at_least_a_point_and_the_client_s_4xx_are_not_the_release_s():
    small = C.compare(recs(4000, 0.03, 0.008, errors=20), recs(4000, 0.03, 0.008, errors=40, seed=5), window_s=3600)
    assert not small["metrics"]["error_rate"]["regression"]  # 0.5 vs 1.0%: below the 1-point floor
    big = C.compare(recs(1000, 0.03, 0.008, errors=5), recs(1000, 0.03, 0.008, errors=40, seed=5), window_s=3600)
    assert big["metrics"]["error_rate"]["regression"] and big["verdict"] == "regression"
    limited = C.compare(recs(300, 0.03, 0.008), recs(300, 0.03, 0.008, seed=5, extra_4xx=200), window_s=3600)
    assert limited["canary"]["requests"] == 300 and not limited["metrics"]["error_rate"]["regression"]


def test_too_little_traffic_waits_and_a_step_that_never_gets_enough_is_rolled_back():
    cmp = C.compare(recs(150, 0.03, 0.008), recs(40, 0.03, 0.008, seed=2), window_s=30 * 60)
    assert cmp["verdict"] == "insufficient" and C.decide(1, cmp, 30 * 60) == "wait"
    assert C.decide(1, cmp, C.POLICY["max_step_s"]) == "rollback"


def test_the_output_sanity_tests_agree_with_scipy():
    st = pytest.importorskip("scipy.stats")
    a, b = {"stop": 380, "length": 15, "other": 5}, {"stop": 250, "length": 40, "other": 10}
    ours = C.chi2_homogeneity(a, b)
    chi2, p, dof, _ = st.chi2_contingency([[a[k] for k in sorted(a)], [b[k] for k in sorted(a)]], correction=False)
    assert ours["df"] == dof == 2 and ours["chi2"] == pytest.approx(chi2, abs=1e-3) and ours["p"] == pytest.approx(p)
    one = C.chi2_homogeneity({"stop": 90, "length": 10}, {"stop": 70, "length": 30})
    chi2, p, dof, _ = st.chi2_contingency([[10, 90], [30, 70]], correction=False)
    assert one["df"] == 1 and one["p"] == pytest.approx(p)
    rnd = random.Random(9)
    xa = [rnd.randint(100, 400) for _ in range(300)]
    xb = [rnd.randint(80, 360) for _ in range(250)]
    ref = st.mannwhitneyu(xb, xa, alternative="two-sided", method="asymptotic", use_continuity=True)
    assert C.mann_whitney_two_sided(xa, xb)["p"] == pytest.approx(ref.pvalue, rel=1e-6)


def test_a_canary_that_answers_empty_more_often_is_rolled_back():
    cmp = C.compare(recs(1000, 0.03, 0.008, seed=1), recs(1000, 0.03, 0.008, seed=2, empty=0.06), window_s=3600)
    assert cmp["metrics"]["empty_answers"]["regression"] and C.decide(0, cmp, 3600) == "rollback"
    near = C.compare(recs(4000, 0.03, 0.008, seed=1, empty=0.01), recs(4000, 0.03, 0.008, seed=2, empty=0.015),
                     window_s=3600)
    assert not near["metrics"]["empty_answers"]["regression"]  # below the 1-point floor


def test_a_canary_whose_answers_stop_at_the_length_limit_far_more_is_rolled_back():
    cmp = C.compare(recs(800, 0.03, 0.008, seed=1), recs(800, 0.03, 0.008, seed=2, length_share=0.30), window_s=3600)
    assert cmp["metrics"]["finish_mix"]["regression"] and cmp["metrics"]["finish_mix"]["largest_shift"] > 0.2
    assert cmp["verdict"] == "regression"


def test_answers_much_shorter_or_longer_are_a_regression_and_a_small_shift_is_not():
    short = C.compare(recs(600, 0.03, 0.008, seed=1), recs(600, 0.03, 0.008, seed=2, out_tokens=150), window_s=3600)
    longer = C.compare(recs(600, 0.03, 0.008, seed=1), recs(600, 0.03, 0.008, seed=2, out_tokens=450), window_s=3600)
    assert short["metrics"]["output_tokens"]["regression"] and longer["metrics"]["output_tokens"]["regression"]
    small = C.compare(recs(3000, 0.03, 0.008, seed=1), recs(3000, 0.03, 0.008, seed=2, out_tokens=330), window_s=3600)
    assert not small["metrics"]["output_tokens"]["regression"] and small["verdict"] == "ok"


def test_an_arm_from_too_few_keys_is_not_judged():
    cmp = C.compare(recs(500, 0.03, 0.008, seed=1), recs(500, 0.03, 0.008, seed=2, keys=5), window_s=3600)
    assert cmp["canary"]["keys"] == 5 and cmp["verdict"] == "insufficient" and C.decide(0, cmp, 3600) == "wait"
