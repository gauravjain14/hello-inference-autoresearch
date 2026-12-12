"""Config search (arc/config_search.py) on a synthetic engine: a planted best, measurement noise, a budget.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_config_search.py
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from arc import config_search as cs

REPO = Path(__file__).resolve().parents[2]
PRICE_H = 4.99  # one H200, list price per hour
# step-time factor per setting value (lower is faster); every other value is 1.0
EFFECT = {"max_batch": {128: 0.92, 32: 1.05}, "chunk": {4096: 0.95, 2048: 0.97}, "gmu": {0.85: 1.01},
          "enable_overlap": {False: 1.10}, "draft_tokens": {3: 0.78}}


def _noise(cfg: dict, dur: float, rep: int, pct: float) -> float:
    h = int(hashlib.sha256(f"{sorted(cfg.items())}|{dur}|{rep}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return 1 + pct / 100 * (2 * h - 1)


def _engine(knobs, effect=EFFECT, noise_pct=1.0, ttft=None):
    def cost(prev, cfg, dur):
        return cs.point_seconds(knobs, prev, cfg, dur, 2, 300) / 3600 * PRICE_H

    def measure(cfg, dur, rep):
        step = 1.0
        for n, v in cfg.items():
            step *= effect.get(n, {}).get(v, 1.0)
        t = (ttft or {}).get(cfg.get("chunk"), 1.0) * 0.4
        return {"score": 100 / step * _noise(cfg, dur, rep, noise_pct), "ttft": t, "cost_usd": cost(None, cfg, dur)}
    return measure, cost


def _search(budget=40.0, fidelity=False, specdec=False, effect=EFFECT, noise_pct=1.0, ttft=None, s=None):
    knobs, refused = cs.space(cs.KNOBS, lambda lane: specdec, fidelity, {**cs.DEFAULTS, **(s or {})})
    inc = cs.incumbent(knobs, {})
    measure, cost = _engine(knobs, effect, noise_pct, ttft)
    out = cs.Search(knobs, inc, measure, cost, budget, {**cs.DEFAULTS, **(s or {})}).run()
    return out, refused, knobs


def test_finds_the_planted_best_with_a_gate():
    out, _, _ = _search(fidelity=True)
    assert out["winner"] is not None, out["stop"]
    got = cs.changed(out["winner"]["cfg"], out["incumbent"])
    assert got == {"max_batch": 128, "chunk": 4096}
    assert out["winner"]["gain_pct"] > 10
    assert out["numerics"] == ["chunk"]
    # the winner changes a numerics setting: its speed-only part is confirmed too, as the fallback if fidelity fails
    assert cs.changed(out["speed_only"]["cfg"], out["incumbent"]) == {"max_batch": 128}


def test_numerics_settings_are_refused_without_a_fidelity_gate():
    out, refused, knobs = _search(fidelity=False, specdec=True)
    names = {k.name for k in knobs}
    assert not {"chunk", "prefix_cache", "draft_tokens", "ARC_ROUTER_MODE"} & names
    why = {r["knob"]: r["why"] for r in refused}
    assert "no fidelity gate" in why["chunk"] and "no fidelity gate" in why["draft_tokens"]
    assert "does not pass it through" in why["decode_batch_sizes"]
    assert all(not p["changed"].keys() & {"chunk", "draft_tokens"} for p in out["points"])  # never measured
    assert cs.changed(out["winner"]["cfg"], out["incumbent"]) == {"max_batch": 128}
    assert out["numerics"] == []


def test_the_router_probe_is_off_unless_the_operator_turns_it_on():
    _, refused, knobs = _search(fidelity=True)
    assert "ARC_ROUTER_MODE" not in {k.name for k in knobs}
    assert any(r["knob"] == "ARC_ROUTER_MODE" and "off by default" in r["why"] for r in refused)
    knobs, _ = cs.space(cs.KNOBS, lambda lane: False, True, {**cs.DEFAULTS, "on": ["ARC_ROUTER_MODE"]})
    assert "ARC_ROUTER_MODE" in {k.name for k in knobs}


def test_a_lane_that_is_off_keeps_its_settings_out():
    _, refused, knobs = _search(fidelity=True, specdec=False)
    assert "draft_tokens" not in {k.name for k in knobs}
    assert any(r["knob"] == "draft_tokens" and "specdec" in r["why"] for r in refused)


def test_the_budget_is_never_crossed():
    full, _, _ = _search(fidelity=True)
    for budget in (0.5, 3.0, 8.0, 15.0, full["spent_usd"] * 0.8):
        out, _, _ = _search(budget=budget, fidelity=True)
        assert out["spent_usd"] <= budget + 1e-9, (budget, out["spent_usd"])
        assert out["points"][-1]["spent_usd"] <= budget + 1e-9 if out["points"] else True
    tiny, _, _ = _search(budget=0.5, fidelity=True)
    assert tiny["winner"] is None and tiny["stop"].startswith("budget")
    assert tiny["points"] == [] and tiny["spent_usd"] == 0  # a search that cannot finish spends nothing


def test_gains_inside_the_noise_are_not_adopted():
    small = {"max_batch": {128: 0.985}}  # 1.5% faster, under a 4% noise
    out, _, _ = _search(effect=small, noise_pct=4.0)
    assert out["winner"] is None
    assert out["noise_pct"] >= 1.0
    inc = [p for p in out["points"] if not p["changed"] and p["rung"] == 0]
    assert len(inc) == cs.DEFAULTS["repeats"]  # the incumbent repeated: that is the noise estimate


def test_a_ttft_regression_disqualifies_a_faster_setting():
    out, _, _ = _search(fidelity=True, ttft={4096: 1.5})  # chunk 4096 is the fastest but its TTFT is 50% worse
    win = cs.changed(out["winner"]["cfg"], out["incumbent"])
    assert win["max_batch"] == 128 and win.get("chunk") != 4096
    assert any(p["changed"] == {"chunk": 4096} for p in out["points"])  # measured, then disqualified


def test_operator_settings_narrow_the_space():
    _, refused, knobs = _search(s={"off": ["gmu"], "values": {"max_batch": [64, 128]}})
    assert any(r["knob"] == "gmu" and "operator" in r["why"] for r in refused)
    assert next(k for k in knobs if k.name == "max_batch").values == (64, 128)


def test_live_settings_skip_the_restart():
    a = cs.Knob("x", (1, 2), 1, False, "live", "")
    b = cs.Knob("y", (1, 2), 1, False, "restart", "")
    assert cs.point_seconds([a, b], {"x": 1, "y": 1}, {"x": 2, "y": 1}, 60, 2, 300) == 120
    assert cs.point_seconds([a, b], {"x": 1, "y": 1}, {"x": 1, "y": 2}, 60, 2, 300) == 420
    assert cs.point_seconds([a, b], None, {"x": 1, "y": 1}, 60, 2, 300) == 420


def test_knob_defaults_are_the_engines_own():
    """KNOBS' defaults are infra/launcher/resin_app.py's DEFAULT_ENGINE (read from its source: it imports modal)."""
    tree = ast.parse((REPO / "infra" / "launcher" / "resin_app.py").read_text())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == "DEFAULT_ENGINE" for t in n.targets))
    engine = ast.literal_eval(node.value)
    for k in cs.KNOBS:
        if k.where == "config" and k.name in engine:
            assert k.default == engine[k.name], k.name
            assert k.default in k.values, k.name
    assert {"max_batch", "chunk", "gmu", "prefix_cache", "enable_overlap", "draft_tokens"} <= {k.name for k in cs.KNOBS}


# ---- every setting of a combination must clear the noise -------------------------------------------------------------
def _seeded(seed: int, step, noise_pct=1.0):
    """A search of two settings, max_batch and gmu, on an engine whose step time is step(cfg), with its own noise."""
    s = {**cs.DEFAULTS, "off": ["enable_overlap"], "values": {"max_batch": [64, 128], "gmu": [0.90, 0.94]}}
    knobs, _ = cs.space(cs.KNOBS, lambda lane: False, False, s)
    inc = cs.incumbent(knobs, {})

    def measure(cfg, dur, rep):
        return {"score": 100 / step(cfg) * _noise({**cfg, "seed": seed}, dur, rep, noise_pct), "ttft": 1.0, "cost_usd": 1}
    return cs.Search(knobs, inc, measure, lambda p, c, d: 1.0, 1e6, s).run()


def test_a_setting_inside_the_noise_does_not_ride_along_in_a_combination():
    """gmu 0.94 is 0.5% faster: under the 1% that counts. A lucky single point puts it into the combination with
    max_batch 128 (8%); the combination's own gain is confirmed easily, so only leaving gmu out shows it adds nothing."""
    rode, adopted = 0, 0
    for seed in range(400):
        out = _seeded(seed, lambda c: (0.92 if c["max_batch"] == 128 else 1.0) * (0.995 if c["gmu"] == 0.94 else 1.0))
        rode += any(p["changed"] == {"max_batch": 128, "gmu": 0.94} for p in out["points"])
        got = cs.changed(out["winner"]["cfg"], out["incumbent"])
        assert got["max_batch"] == 128  # the real gain is never lost with it
        adopted += "gmu" in got
    assert rode >= 50  # measured: 90 of 400 seeds draw the lucky point
    assert adopted <= 10  # measured: 5 still draw lucky repeats too (63 before settings were checked one by one)


def test_two_settings_that_share_one_gain_are_not_both_adopted():
    for seed in range(10):
        out = _seeded(seed, lambda c: 0.92 if c["max_batch"] == 128 or c["gmu"] == 0.94 else 1.0)
        assert len(cs.changed(out["winner"]["cfg"], out["incumbent"])) == 1, seed
        assert out["winner"]["gain_pct"] > 5


def test_settings_that_each_add_their_own_gain_are_both_adopted():
    for seed in range(10):
        out = _seeded(seed, lambda c: (0.92 if c["max_batch"] == 128 else 1.0) * (0.95 if c["gmu"] == 0.94 else 1.0))
        assert cs.changed(out["winner"]["cfg"], out["incumbent"]) == {"max_batch": 128, "gmu": 0.94} and not out["dropped"]


def test_a_combination_that_cannot_be_checked_is_not_adopted():
    s = {**cs.DEFAULTS, "off": ["enable_overlap"], "values": {"max_batch": [64, 128], "gmu": [0.90, 0.94]}}
    knobs, _ = cs.space(cs.KNOBS, lambda lane: False, False, s)

    def measure(cfg, dur, rep):
        both = cfg["max_batch"] == 128 and cfg["gmu"] == 0.94
        if dur > 120 and not both and cfg != cs.incumbent(knobs, {}):
            return {"error": "the engine did not start", "cost_usd": 1}
        return {"score": 100 / ((0.92 if cfg["max_batch"] == 128 else 1) * (0.95 if cfg["gmu"] == 0.94 else 1)),
                "ttft": 1.0, "cost_usd": 1}
    out = cs.Search(knobs, cs.incumbent(knobs, {}), measure, lambda p, c, d: 1.0, 1e6, s).run()
    assert out["winner"] is None and "could not all be checked" in out["stop"]


def test_live_prune_drops_wasteful_knobs_and_oversized_batches():
    knobs, refused = cs.space(cs.KNOBS, lambda lane: False, True, cs.DEFAULTS, max_conc=16, live_prune=True)
    names = [k.name for k in knobs]
    assert names == ["chunk", "gmu"]
    assert next(k for k in knobs if k.name == "gmu").values == (0.90, 0.94)
    why = {r["knob"]: r["why"] for r in refused}
    assert "max concurrency (16)" in why["max_batch"]
    assert "regresses live workloads" in why["prefix_cache"]
    assert "regresses live workloads" in why["enable_overlap"]
