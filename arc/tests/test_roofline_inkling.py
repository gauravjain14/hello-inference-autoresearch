"""Inkling's roofline file: same schema as DeepSeek's, and no bound above its measured time."""
import json
from pathlib import Path

import pytest

from arc.planner import roofline as R
from arc.planner import roofline_inkling as I

ROOT = Path(__file__).resolve().parents[2]


def test_it_has_the_same_schema_and_no_bound_beats_a_measured_time():
    d = I.build(now="2026-12-03T11:00:00-08:00", commit="x")
    assert d["schema"] == R.SCHEMA and d["hardware"]["count"] == 1
    keys = {"id", "layout", "split", "runs_today", "phase", "draft_k", "bounds_ms", "bound_ms", "binds", "measured_ms", "measured_all", "gap_x"}
    n = 0
    for r in d["rows"]:
        assert keys <= set(r) and r["bounds_ms"]["network"]["value"] == 0.0  # one GPU sends nothing
        if r["measured_ms"]["value"] is not None:
            n += 1
            assert r["bound_ms"] < r["measured_ms"]["value"]
    assert n == 4 and len({r["id"] for r in d["rows"]}) == len(d["rows"])  # 1 user at 8k and 227k, 16 users, a prompt
    assert all((e["finding_id"] is None) == (e["label"] != "measured") for e in d["hardware"]["quantities"].values())


def test_the_three_runs_of_the_middle_layers_are_counted_three_times():
    m = I.Model()
    assert [m.runs[i] for i in (5, 6, 17, 18)] == [1, 3, 3, 1] and sum(m.runs) == 48


def test_every_expert_has_the_same_number_of_parameters():
    """3 x 2304 x 1152, whatever format the layer stores it in."""
    p = {round(x["expert_params"]) for x in I.Model().layers}
    assert p == {3 * 2304 * 1152}


def test_runs_today_is_the_registrys_own_verdict():
    """Every row says what the product's registry says for Inkling-2-Mini on 1x H200 (resin_runner), never a hand-kept
    line: offered since its quality gate passed (lane-v0's qualification), refused with the registry's reason before."""
    from infra.launcher.registry import resin_runner
    rr = resin_runner("thinkingmachines/Inkling-2-Mini", "H200", 1)
    today = I.runs_today()
    assert today["can"] is bool(rr["supported"]) and today["where"] == "infra/launcher/registry.py resin_runner"
    if not rr["supported"]:
        assert rr["reason"] in today["why"]
    d = I.build(now="2026-12-03T11:00:00-08:00", commit="x")
    assert all(r["runs_today"] == today for r in d["rows"])


def test_the_measured_rows_match_their_files():
    import os
    live = Path(os.environ.get("ARC_CANON_REPO") or (Path(__file__).resolve().parents[2]))
    for x in json.loads((R.FIX / "inkling_measured.json").read_text())["rows"]:
        f = live / x["source"].split(" ")[0]
        if not f.exists():
            return
        if "kernel-cost-fit" in f.name:  # D-b1-1: kernel time per step at a context
            assert json.loads(f.read_text())["by_context"][str(x["context"])]["kernel_ms"] == pytest.approx(x["ms"], abs=5e-4)
            continue
        step = json.loads(f.read_text())["result"]["step"]
        if x["phase"] == "decode":
            assert any(r["batch"] == x["size"] and r["wall_ms"] == x["ms"] for r in step["regimes"])
        else:
            assert step["prefill"]["tokens"] == x["size"] and step["prefill"]["wall_ms"] == x["ms"]


def test_the_decode_rows_use_the_measured_distinct_experts_where_measured_and_say_so():
    d = I.build(now="2026-12-04T10:00:00-08:00", commit="x")
    one = {r["context"]: r for r in d["rows"] if r["phase"] == "decode" and r["users"] == 1}
    assert set(one) == {8192, 227000} and {r["users"] for r in d["rows"] if r["phase"] == "decode"} == {1, 2, 4, 8, 16}
    inp = one[8192]["bounds_ms"]["memory"]["inputs"]
    assert inp["distinct_experts_per_layer"] == 30.3 and inp["distinct_experts_from"].startswith("measured")
    sixteen = next(r for r in d["rows"] if r["phase"] == "decode" and r["users"] == 16)
    assert sixteen["bounds_ms"]["memory"]["inputs"]["distinct_experts_from"].startswith("uniform")
    assert one[8192]["measured_ms"]["value"] == 9.053 and one[227000]["measured_ms"]["value"] == 12.262
    assert {r["tokens"] for r in d["rows"] if r["phase"] == "prefill"} == {8192, 100000}
