"""The roofline file: every bound is a bound, every measured number has a source, and the JSON keeps its schema."""
import copy
import json
from pathlib import Path

import pytest

from arc.planner import roofline as R

ROOT = Path(__file__).resolve().parents[2]
NOW = "2026-12-03T11:00:00-08:00"
FIELDS = {"id", "layout", "split", "runs_today", "phase", "draft_k", "bounds_ms", "bound_ms", "binds", "measured_ms", "measured_all", "gap_x"}


@pytest.fixture(scope="module")
def d():
    return R.build(now=NOW)


def test_the_schema_is_the_one_sent_to_the_app(d):
    assert d["schema"] == "arc.roofline/1" and set(d) >= {"schema", "generated", "commit", "model", "hardware", "rows", "rankings", "target", "sources"}
    for r in d["rows"]:
        assert FIELDS <= set(r) and (("users" in r) ^ ("tokens" in r))
        assert set(r["split"]) == {"tp", "attn_dp", "cp", "ep", "replicas", "chunk"} and set(r["runs_today"]) == {"can", "why", "where"}
        assert set(r["bounds_ms"]) == {"memory", "compute", "network"} and all({"value", "formula", "inputs", "label"} <= set(b) and b["label"] == "calculated" for b in r["bounds_ms"].values())
        assert set(r["measured_ms"]) == {"value", "label", "mode", "commit", "source"}
    assert len({r["id"] for r in d["rows"]}) == len(d["rows"])  # ids are unique: the app keys on them


def test_a_bound_never_exceeds_what_was_measured_beside_it(d):
    n = 0
    for r in d["rows"]:
        if r["measured_ms"]["value"] is not None:
            n += 1
            assert r["bound_ms"] < r["measured_ms"]["value"], r["id"]  # a real step is slower than its bound, always
            assert r["gap_x"] == round(r["measured_ms"]["value"] / r["bound_ms"], 2)
    assert n >= 8


def test_every_measured_number_names_its_file_and_is_in_the_record(d):
    for r in d["rows"]:
        for x in r["measured_all"]:
            assert x["source"] and x["commit"] and x["mode"]
        if r["measured_ms"]["value"] is None:
            assert r["measured_ms"]["label"] == "not measured" and r["gap_x"] is None


def test_the_measured_values_are_the_ones_in_the_records():
    import os
    from arc.planner.roofline_collect import collect
    live = Path(os.environ.get("ARC_CANON_REPO") or (Path(__file__).resolve().parents[2]))
    if not (live / "runs/dsv41-h200/ledger/stack.jsonl").exists() or not (live / "state/gpu_smoke/ds-proofb2-1203-072836.json").exists():
        pytest.skip("the run records are not in git, and not on this machine")
    assert collect(live)["rows"] == json.loads((R.FIX / "roofline_measured.json").read_text())["rows"]  # the ledger grows; the values may not change


def test_the_datasheet_is_never_called_measured(d):
    for q, e in d["hardware"]["quantities"].items():
        assert e["label"] in ("measured", "datasheet", "unknown"), q
        assert (e["finding_id"] is not None) == (e["label"] == "measured")
        assert e["value"] is not None or e["label"] in ("unknown", "measured")  # measured as not supported (FP4 on H200) is a measurement


def test_a_measured_finding_replaces_the_datasheet_and_moves_the_bound(monkeypatch, d):
    hw = copy.deepcopy(d["hardware"]["quantities"])
    hw[R.MEMORY_RATE] = {"value": 1.0, "unit": "TB/s", "label": "measured", "finding_id": "hw/h200/hbm_read_tbs", "source": "knowledge base finding hw/h200/hbm_read_tbs"}
    b = R.build(hw=hw, now=NOW)
    old = {r["id"]: r for r in d["rows"]}
    for r in b["rows"]:
        if r["phase"] == "decode" and r["binds"] == "memory":
            assert r["bound_ms"] > old[r["id"]]["bound_ms"]
    assert "knowledge base" in b["hardware"]["note"]


def test_the_engine_rows_say_what_can_run_and_where(d):
    can = {r["layout"]: r["runs_today"]["can"] for r in d["rows"]}
    assert can["ADP4 + EP4"] and can["CP4 + EP4, chunk 4,096 (ours)"] and not can["TP4 + EP4 (InferenceX, Baseten)"] and not can["TP2 + EP2, 2 replicas"]
    text = (ROOT / "engine/resin/models/cuda/resin_models_cuda/deepseek_v41/cuda.py").read_text().splitlines()
    assert "attn_tp=False" in text[322], "the cited line moved: update SPLITS"


def test_the_bound_is_the_largest_of_the_three_limits(d):
    for r in d["rows"]:
        vals = {k: v["value"] for k, v in r["bounds_ms"].items()}
        assert r["binds"] == max(vals, key=vals.get) and abs(r["bound_ms"] - max(vals.values())) < 1e-3


def test_more_users_or_a_longer_prompt_never_shortens_a_bound(d):
    by = {(r["layout"], r["phase"], r.get("users") or r.get("tokens")): r["bound_ms"] for r in d["rows"]}
    for sp in R.SPLITS:
        users = [by[(sp.name, "decode", u)] for u in (1, 2, 4, 8, 16)]
        assert users == sorted(users)
        assert by[(sp.name, "prefill", 8192)] < by[(sp.name, "prefill", 100000)]


def test_the_question_below_six_ms_is_answered_by_bound_only(d):
    below = d["target"]["rows_that_can_be_below_by_bound"]
    assert below and all(d_ in {r["id"] for r in d["rows"]} for d_ in below)
    for r in d["rows"]:
        if r["phase"] == "decode":
            assert (r["id"] in below) == (r["bound_ms"] < 6.0)
    assert not [i for i in below if i.endswith("/decode/16")]  # at 16 users no layout's bound is below 6 ms


def test_the_assumption_that_could_break_a_bound_is_on_the_record(d):
    assert any("not a strict lower bound" in a for a in d["assumptions"])


def test_the_built_file_and_the_page_agree(tmp_path, d):
    md = R.markdown(d)
    assert "CP4 + EP4, chunk 4,096 (ours)" in md and "not measured" in md
    assert all(e["label"] in md for e in d["hardware"]["quantities"].values())  # every number says where it is from
    json.dumps(d)  # plain data


def test_the_checkpoint_header_file_matches_its_summary():
    import os
    base = Path(os.environ.get("ARC_CANON_REPO") or (Path(__file__).resolve().parents[2]))
    f = base / "runs/dsv41-h200/artifacts/lane_a/tensors.json"
    if not f.exists():
        pytest.skip("the tensor headers are an artifact, not in git")
    import hashlib
    w = json.loads((R.FIX / "deepseek_v41_weights.json").read_text())
    assert hashlib.sha256(f.read_bytes()).hexdigest() == w["source"]["sha256"]


def test_the_memory_bound_uses_the_read_bandwidth_and_says_so(d):
    assert R.MEMORY_RATE == "hbm_read_tbs"
    assert all("read bandwidth" in r["bounds_ms"]["memory"]["formula"] for r in d["rows"])
    assert "hbm_read_tbs" in d["hardware"]["quantities"]


def test_the_measured_steps_are_steps_never_an_inter_token_latency():
    """The lead (2026-12-04): DeepSeek's 16-user row showed the v0 load's ITL p50 (19.49 ms, drafting off) as its
    measured step, 1.27x a bound that assumes 5 drafts. The measured table holds step times only; at 16 users that is
    ds-proofb2's 42.39 ms (16 requests decoding steadily), 2.76x the bound."""
    import json as _json
    from pathlib import Path as _P
    rows = _json.loads((_P(__file__).parents[1] / "planner" / "fixtures" / "roofline_measured.json").read_text())["rows"]
    assert not [r for r in rows if "ITL" in r["mode"] or "itl" in r["source"]]
    assert [r["ms"] for r in rows if r["phase"] == "decode" and r["size"] == 16] == [42.3943]
