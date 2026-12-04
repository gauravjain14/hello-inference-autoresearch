"""The Run page's communication section (arc/comm_view.py): a profile window's comm accounting, per collective kind, with
each GPU's waiting, exposed against hidden time, bandwidth against the probed peak and seconds per hour lost; newest
window per regime; nothing invented when the accounting lacks a field."""
from __future__ import annotations

import json

from arc import comm_view, ledger, stages_app


def test_a_profile_windows_accounting_by_kind_and_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(stages_app, "_index", None)
    monkeypatch.setattr(stages_app, "_homes", None)
    monkeypatch.setattr(stages_app, "_worktrees", lambda: [])
    monkeypatch.delenv("ARC_APP_HOMES", raising=False)
    rd = tmp_path / "runs" / "r" / "profile" / "A"
    rd.mkdir(parents=True)
    (tmp_path / "runs" / "r" / "ledger").mkdir(parents=True)
    acc = {"world": 4, "steps": 10, "per_step": {"skew_ms": 0.8, "exposed_transfer_ms": 1.2}, "lost_s_per_h": {"skew": 120.0, "exposed_transfer": 180.0, "under_bandwidth": 40.0},
           "under_bandwidth": "measured", "collectives": {
               "nccl_all_reduce_a": {"kind": "all_reduce", "transfer_ms": 0.5, "skew_ms": 0.3, "exposed_transfer_ms": 0.4, "wait_ms": {"0": 0.1, "1": 0.4},
                                     "exposed_ms": {"0": 0.4, "1": 0.5}, "hidden_ms": {"0": 0.2, "1": 0.1}, "bus_gbs": 150.0, "peak_gbs": 360.0, "under_bandwidth_ms": 0.2},
               "custom_ar_b": {"kind": "all_reduce", "transfer_ms": 0.25, "skew_ms": 0.1, "exposed_transfer_ms": 0.2, "wait_ms": {"0": 0.05, "1": 0.1},
                               "exposed_ms": {"0": 0.2, "1": 0.2}, "hidden_ms": {"0": 0.0, "1": 0.0}},
               "a2a_dispatch": {"kind": "all_to_all", "transfer_ms": 1.0, "skew_ms": 0.4, "exposed_transfer_ms": 0.6, "wait_ms": {"0": 0.2, "1": 0.6},
                                "exposed_ms": {"0": 0.6, "1": 0.7}, "hidden_ms": {"0": 0.4, "1": 0.3}}}}
    (rd / "D1.json").write_text(json.dumps({"windows": [{"regime": "decode b8", "recorded": {"comm_split": {"accounting": acc}}}]}))
    d = comm_view.comm("r")
    (w,) = d["windows"]
    assert w["regime"] == "decode b8" and w["lost_s_per_h"]["skew"] == 120.0 and w["source"].endswith("D1.json windows[0]")
    ar = next(k for k in w["kinds"] if k["kind"] == "all_reduce")
    assert ar["transfer_ms"] == 0.75 and ar["wait_ms"] == {"0": 0.15, "1": 0.5} and ar["bus_gbs"] == 150.0 and ar["peak_gbs"] == 360.0
    a2a = next(k for k in w["kinds"] if k["kind"] == "all_to_all")
    assert a2a["bus_gbs"] is None and a2a["under_bandwidth_ms"] is None   # not recorded: not invented
    assert w["kinds"][0]["kind"] == "all_to_all"   # the largest first


def test_no_accounting_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(stages_app, "_index", None)
    monkeypatch.setattr(stages_app, "_homes", None)
    monkeypatch.setattr(stages_app, "_worktrees", lambda: [])
    (tmp_path / "runs" / "r" / "ledger").mkdir(parents=True)
    d = comm_view.comm("r")
    assert d["windows"] == [] and "no collective accounting" in d["why"]
