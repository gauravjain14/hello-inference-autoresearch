"""The research view's records (arc/model_research.py): the launch line's correctness before and after, and the ranked
levers the lanes recorded for a model, read as the records give them."""
from __future__ import annotations

import json

import pytest

from arc import ledger, model_research, stages_app


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.delenv("ARC_APP_HOMES", raising=False)
    monkeypatch.setattr(stages_app, "_worktrees", lambda: [])
    monkeypatch.setattr(stages_app, "_homes", None)
    for r in ("launch-x-h200x1", "fixedbench-x-h200x1-1203"):
        (tmp_path / "runs" / r).mkdir(parents=True)
    return tmp_path


def test_correctness_reads_the_newest_records_before_and_after(home):
    ledger.append("launch-x-h200x1", "alerts", {"t": "2026-12-04T08:00:00-0800", "kind": "quality_alert", "title": "decode disagrees with prefill"})
    ledger.append("launch-x-h200x1", "alerts", {"t": "2026-12-04T09:53:14-0800", "kind": "quality_alert", "title": "Fix verified",
                                                "before": {"mean_abs_dlogprob": "up to 0.34", "max_nats": "21-38", "top1": "down to 0.88", "runs": ["a"]},
                                                "after": {"mean_abs_dlogprob": "0.004-0.019", "max_nats": "0.13-0.87", "top1": "0.977-0.996", "runs": ["b", "c"]}})
    c = model_research._correctness("m/X")
    assert c["title"] == "Fix verified"
    assert [(x["before"], x["after"]) for x in c["before_after"]] == [("up to 0.34", "0.004-0.019"), ("21-38", "0.13-0.87"), ("down to 0.88", "0.977-0.996")]
    assert c["runs"] == {"before": ["a"], "after": ["b", "c"]}


def test_no_correctness_record_is_none(home):
    assert model_research._correctness("m/Y") is None


def test_plan_ranks_the_newest_familys_levers_with_their_status(home):
    rid = "fixedbench-x-h200x1-1203"
    ledger.append(rid, "levers", {"t": "2026-12-03T21:46:09-0800", "kind": "lever_proposed", "lever": "old, no family", "rank": 1})
    ledger.append(rid, "levers", {"t": "2026-12-04T09:53:14-0800", "kind": "lever_proposed", "lever": "cache fix", "family": "x2", "rank": 1,
                                  "rule": "decode disagrees", "prediction": "1 user: +15%", "state": "measuring"})
    ledger.append(rid, "levers", {"t": "2026-12-04T09:53:55-0800", "kind": "lever_proposed", "lever": "megakernel", "family": "x2", "rank": 6, "state": "paused"})
    ledger.append(rid, "levers", {"t": "2026-12-04T09:53:15-0800", "kind": "lever_proposed", "lever": "decode turns", "family": "x2", "rank": 2})
    ledger.append(rid, "levers", {"t": "2026-12-04T09:53:16-0800", "kind": "lever_status", "lever": "cache fix", "family": "x2", "status": "testing", "setting": "s-fix"})
    p = model_research._plan("m/X")
    assert p["family"] == "x2"
    assert [x["lever"] for x in p["levers"]] == ["cache fix", "decode turns", "megakernel"]
    assert p["levers"][0]["status"] == "testing" and p["levers"][0]["prediction"] == "1 user: +15%"


def test_plan_says_where_a_lever_stands_now_and_a_measured_kernel_boundary(home):
    rid = "fixedbench-x-h200x1-1203"
    ledger.append(rid, "levers", {"t": "2026-12-04T09:53:55-0800", "kind": "lever_proposed", "lever": "megakernel", "family": "x2", "rank": 6,
                                  "prediction": "step -2.2 ms", "state": "milestone 0 paused"})
    ledger.append(rid, "levers", {"t": "2026-12-04T10:23:51-0800", "kind": "lever_status", "lever": "megakernel", "family": "x2", "status": "rethink",
                                  "evidence": "Triton route killed: 67.1 us vs 49.95 us; boundaries cost 0.46 us each chained. Remaining: CUDA, -1.0 to -1.3 ms per step"})
    p = model_research._plan("m/X")
    assert p["levers"][0]["now"].startswith("Triton route killed") and p["levers"][0]["status"] == "rethink"
    assert p["kernel_boundary_us"] == 0.46


def test_a_published_row_in_the_sweep_is_named_published_and_one_of_another_test_is_left_out(monkeypatch):
    """The bench lane (Dec 4): the sweep's reference now holds InferenceX rows recorded with the fixed benchmark's config
    (stages_app.fixed_points); the standing names them published, never measured. _published keeps only same-test rows."""
    from arc import model_research as MR
    r = {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "count": 4, "sweep": {
        "reference": [{"conc": 1, "tput_per_gpu": 5635.4, "source": {}, "published": "https://inferencex.example (row 1)"},
                      {"conc": 16, "tput_per_gpu": 26000.0, "source": {}}],
        "ours": {"s": [{"conc": 16, "tput_per_gpu": 18206.4}]}}}
    monkeypatch.setattr(MR, "_published", lambda model, gpus, engine="vllm": {})
    st = MR._standing(r, {"setting": "s", "label": "S"})
    kinds = {x["users"]: x["reference_kind"] for x in st["loads"]}
    assert kinds[1] == "published" and kinds[16] == "measured" and kinds[2] is None
    one = next(x for x in st["loads"] if x["users"] == 1)
    assert one["published"]["source"] == "https://inferencex.example (row 1)" and one["published"]["tput_per_gpu"] == 5635.4
    assert MR._published_differs({"gpus": 8}, "deepseek-ai/DeepSeek-V4.1-Flash")  # another test: left out


def test_a_status_that_restates_the_prediction_and_gap_wins(home):
    rid = "fixedbench-x-h200x1-1203"
    ledger.append(rid, "levers", {"t": "2026-12-04T09:53:55-0800", "kind": "lever_proposed", "lever": "megakernel", "family": "x2", "rank": 6,
                                  "rule": "fixed per-kernel cost", "prediction": "step -2.2 ms", "state": "paused"})
    ledger.append(rid, "levers", {"t": "2026-12-04T10:24:33-0800", "kind": "lever_status", "lever": "megakernel", "family": "x2", "status": "rethink", "rank": 6,
                                  "gap": "small-op latency: 4.5 ms per step", "prediction": "full CUDA version: -1.0 to -1.3 ms per step", "state": "rethink: CUDA route scoped"})
    lv = model_research._plan("m/X")["levers"][0]
    assert (lv["rule"], lv["prediction"], lv["now"]) == ("small-op latency: 4.5 ms per step", "full CUDA version: -1.0 to -1.3 ms per step", "rethink: CUDA route scoped")


def _sweep_r(ours, measuring=()):
    ref = [{"conc": c, "tput_per_gpu": v, "source": {}} for c, v in ((1, 16392.3), (8, 35332.7), (16, 10585.1))]
    return {"model": "thinkingmachines/Inkling-2-Mini", "count": 1, "candidates": [],
            "sweep": {"reference": ref, "measuring": list(measuring),
                      "ours": {s: [{"conc": c, "tput_per_gpu": v, "source": {"t": t}} for c, v, t in ps] for s, ps in ours.items()}}}


def test_the_page_is_about_the_newest_setting_that_no_decision_supersedes(monkeypatch):
    """The lead (2026-12-04 ~10:45): one setting at every load, the current candidate: the newest setting with measured
    loads that no recorded decision supersedes. A load still running shows measuring, never another setting's number;
    every other setting is behind other_settings."""
    from arc import model_research as MR
    monkeypatch.setattr(MR, "superseded_settings", lambda model: {})
    r = _sweep_r({"old": [(1, 13337.8, 100.0), (8, 28060.9, 110.0), (16, 13929.6, 120.0)],
                  "new": [(1, 15898.3, 200.0), (8, 36522.1, 210.0)]},
                 measuring=[{"side": "ours", "setting": "new", "conc": 16, "state": "measuring"}])
    best, others = MR.current_setting(r)
    assert best["setting"] == "new" and [o["setting"] for o in others] == ["old"]
    st = MR._standing(r, best)
    row16 = next(x for x in st["loads"] if x["users"] == 16)
    assert row16["ours"] is None and row16["measuring"] == "measuring"  # not old's 13,929.6


def test_a_superseded_setting_never_heads_the_page_even_when_it_is_the_newest(monkeypatch):
    from arc import model_research as MR
    r = _sweep_r({"ringfix": [(1, 15898.3, 200.0)], "fsl-tier": [(1, 13337.8, 300.0)], "close": []})
    monkeypatch.setattr(MR, "superseded_settings", lambda model: {"fsl-tier": {"by": "ringfix", "why": "open finding"}})
    best, others = MR.current_setting(r)
    assert best["setting"] == "ringfix"  # fsl-tier is newer but superseded; close has no measured load yet
    assert others == [{"setting": "fsl-tier", "label": "fsl-tier", "first_load_t": 300.0,
                       "superseded": {"by": "ringfix", "why": "open finding"}}]


def test_supersession_is_read_from_the_settings_stream_and_a_later_record_can_restore(monkeypatch, tmp_path):
    from arc import ledger, model_research as MR, stages_app
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(stages_app, "homes", lambda: [])
    run = "fixedbench-inkling-2-mini-h200x1-test"
    ledger.append(run, "settings", {"kind": "setting_superseded", "setting": "a", "by": "b", "why": "w"})
    ledger.append(run, "settings", {"kind": "setting_superseded", "setting": "c", "by": "b", "why": "w"})
    ledger.append(run, "settings", {"kind": "setting_superseded", "setting": "c", "by": None, "why": "restored"})
    got = MR.superseded_settings("thinkingmachines/Inkling-2-Mini")
    assert set(got) == {"a"} and got["a"]["by"] == "b" and "settings record 1" in got["a"]["record"]
