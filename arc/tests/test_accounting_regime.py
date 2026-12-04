"""The served workload's time accounting (arc.accounting.workload_regime): one share per concurrency point from
summed step time, mixed steps split by prompt tokens; and its match to a run's workload."""
from __future__ import annotations

from arc import accounting
from infra.launcher.diag import step_mix_of

W = {"kind": "agentx", "mode": "fast", "conc": [1, 16], "isl": None, "osl": None, "trace_name": None}
PTS = [{"conc": 1}, {"conc": 16}]


def _steps(prefill: int, mixed: int, decode: int, pre_ms=100.0, mix_ms=110.0, dec_ms=10.0, ctx=2048, gen=8):
    return ([{"ctx_tokens": ctx, "gen_reqs": 0, "elapsed_ms": pre_ms}] * prefill
            + [{"ctx_tokens": ctx, "gen_reqs": gen, "elapsed_ms": mix_ms}] * mixed
            + [{"ctx_tokens": 0, "gen_reqs": gen, "elapsed_ms": dec_ms}] * decode)


def test_summed_time_with_mixed_steps_split_by_prompt_tokens():
    mix = step_mix_of(_steps(prefill=1, mixed=2, decode=10, ctx=192, gen=64))
    # prompt time: 100 + 2 x 110 x 192/256 = 265; total 100 + 220 + 100 = 420
    assert abs(mix["prefill_time_frac"] - 265 / 420) < 1e-4
    assert mix["time_ms"] == {"prefill": 100.0, "mixed": 220.0, "mixed_prefill": 165.0, "decode": 100.0}


def test_one_share_per_concurrency_point():
    sig = {"step_mix_by_conc": {"1": step_mix_of(_steps(0, 0, 50)), "16": step_mix_of(_steps(5, 5, 20))}}
    r = accounting.workload_regime(W, PTS, sig)
    assert r["measured_conc"] == [1, 16] and r["bound_by_conc"] == {"1": "decode", "16": "prefill"}
    assert r["shares"]["1"] == 0.0 and r["prefill_share"] == round(r["shares"]["16"] / 2, 3)


def test_a_measured_time_share_is_used_as_given():
    sig = {"step_mix_by_conc": {"16": {"prefill_time_frac": 0.604, "basis": "cold prefill 725 s of a 1,200 s window"}}}
    r = accounting.workload_regime({**W, "conc": [16]}, [{"conc": 16}], sig)
    assert r["prefill_share"] == 0.604 and r["bound"] == "prefill" and "725 s" in r["basis"]


def test_counts_alone_are_not_a_regime():
    sig = {"step_mix_by_conc": {"16": {"prefill_steps_frac": 0.4, "mixed_steps_frac": 0.3}}}
    assert accounting.workload_regime(W, PTS, sig) is None
    assert accounting.workload_regime(W, PTS, None) is None
    assert accounting.workload_regime(W, [], {"step_mix_by_conc": {"1": {"prefill_time_frac": 0.2}}}) is None


def test_a_regime_covers_a_workload_only_with_every_point_and_the_same_shape():
    sig = {"step_mix_by_conc": {"1": {"prefill_time_frac": 0.2}, "16": {"prefill_time_frac": 0.7}}}
    r = accounting.workload_regime(W, PTS, sig)
    assert accounting.regime_matches(r, W)
    assert not accounting.regime_matches(r, {**W, "conc": [1, 16, 64]})
    for k, v in (("mode", "official"), ("kind", "fixed"), ("isl", 8192), ("osl", 1024), ("trace_name", "t.jsonl")):
        assert not accounting.regime_matches(r, {**W, k: v}), k
    partial = accounting.workload_regime(W, PTS, {"step_mix_by_conc": {"16": {"prefill_time_frac": 0.7}}})
    assert not accounting.regime_matches(partial, W)  # c1 has no share
