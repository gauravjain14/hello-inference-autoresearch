"""CPU tests for the gate's automatic stability step (infra/h200/stability_probe.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import stability_probe as sp  # noqa: E402


def _fixed(row=2, positions=(33,), extra_reasons=()):
    reasons = [f"row regression on row {row}: mean KL 0.2302 vs 0.0388", *extra_reasons]
    pos = [{"row": row, "position": p, "after": 12.6, "before": 0.02, "gating": True} for p in positions]
    if pos:
        reasons.append(f"position regression on short rows: {[(row, p) for p in positions]}")
    return {"verdict": "fail", "reasons": reasons, "positions": pos}


def _summary(self_kl, row=2, pos=33):
    return {f"r{row}p{pos}": {"row": row, "position": pos, "max_self_kl": self_kl, "worst_variant": "trunc",
                              "causal_prefix_bit_identical": True}}


def test_isolated_spikes_are_probed_and_diffuse_failures_are_not():
    picked = sp.cases(_fixed())
    assert [(c["row"], c["positions"], c["probe"]) for c in picked] == [(2, [33], True)]
    assert sp.targets(picked) == [(2, 33)]
    assert sp.cases(_fixed(positions=(10, 20, 30, 40)))[0]["probe"] is False
    diffuse = sp.cases({"verdict": "fail", "reasons": ["row regression on row 5: mean KL 0.1 vs 0.01"],
                        "positions": []})
    assert diffuse[0]["probe"] is False and diffuse[0]["reason"] == "no isolated spike"
    assert sp.cases({"verdict": "pass", "reasons": [], "positions": []}) == []


def test_self_disagreement_beyond_half_the_spike_is_bistable_and_passes():
    case_list = sp.cases(_fixed())
    classified = sp.classify(case_list, _summary(12.1))
    assert classified[0]["classification"] == "bistable"
    after = sp.apply(_fixed(), classified)
    assert after["pass"] is True and after["verdict"] == "pass (bistable)" and after["bistable_positions"] == [(2, 33)]


def test_small_self_disagreement_stays_a_regression():
    for self_kl in (0.4, 3.0):  # under 1 nat; over 1 nat but under half the 12.6-nat spike
        classified = sp.classify(sp.cases(_fixed()), _summary(self_kl))
        assert classified[0]["classification"] == "regression"
        assert sp.apply(_fixed(), classified)["pass"] is False


def test_unprobed_failing_rows_keep_the_fail():
    fixed = _fixed(extra_reasons=("row regression on row 5: mean KL 0.1 vs 0.01",))
    after = sp.apply(fixed, sp.classify(sp.cases(fixed), _summary(12.1)))
    assert after["pass"] is False and after["bistable_positions"] == [(2, 33)]


def test_missing_probe_output_keeps_the_fail():
    classified = sp.classify(sp.cases(_fixed()), {})
    assert classified[0]["classification"] == "probe missing"
    assert sp.apply(_fixed(), classified)["pass"] is False


def test_passing_checks_are_untouched():
    ok = {"verdict": "pass", "reasons": [], "positions": []}
    assert sp.apply(ok, []) is ok
