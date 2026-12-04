"""The live system's timeline on the Live tab: every event from its ledger, void marked void, live speeds left out."""
from __future__ import annotations

import json

import pytest

from arc import ledger, live2_app as l2


@pytest.fixture
def line(tmp_path, monkeypatch):
    monkeypatch.setattr(l2, "HOME", tmp_path)
    monkeypatch.setattr(l2, "_doc", lambda: ("abc", "**What a promotion means: not worse.** It does not mean better.\n\nWhat to know before relying on it:\n"
                                             "- **One.** Live was five times as high. Not explained.\n- Two.\n\nEnd"))
    d = tmp_path / "runs" / l2.LINE / "ledger"
    d.mkdir(parents=True)

    def put(stream, *recs):
        prev, out = ledger.GENESIS, []
        for r in recs:
            sha = __import__("hashlib").sha256((prev + ledger._canon(r)).encode()).hexdigest()
            out.append(json.dumps({"rec": r, "prev": prev, "sha": sha}))
            prev = sha
        (d / f"{stream}.jsonl").write_text("\n".join(out) + "\n")
    for s in l2.KEEP:
        put(s)
    return put


T = "2026-12-03T0{}:00-0800"


def _promoted(put):
    put("releases", {"t": T.format("6:18"), "kind": "release_built", "version": "rel-a", "engine_commit": "0638c97aaaa"},
        *[{"t": T.format(f"7:0{i}"), "kind": "deploy_started", "version": "rel-a", "mode": "canary"} for i in range(3)],
        {"t": T.format("7:44"), "kind": "canary_ended", "version": "rel-a", "result": "promoted", "why": "2 windows no worse", "summary": "canary rel-a promoted"})
    put("live", *[{"t": T.format(m), "kind": "canary_window", "version": "rel-a", "no_worse": True, "split": {"sessions": [240, 292], "got": 0.55},
                   "summary": "no worse: p90 interactivity +420.1% (z -19.6), p90 first token x0.16 (z -19.3)"} for m in ("7:38", "7:44")])


def test_the_promotion_says_its_try_and_its_split(line):
    _promoted(line)
    d = l2.live()
    assert d["promoted"]["engine"] == "0638c97" and d["tries"] == 3 and d["split"] == 0.55 and d["verdicts"] == 2
    assert all(d["chain"].values())


def test_live_speeds_and_addresses_are_left_out_and_the_verdict_stays(line):
    _promoted(line)
    line("control", {"t": T.format("7:50"), "kind": "operator_note", "summary": "see https://x.modal.direct: p90 interactivity -16.1% (z 0.9), p90 TTFT x2.03; p90 TTFT up more than 10% in 4 strata"})
    texts = " | ".join(e["text"] for e in l2.live()["events"])
    assert "420" not in texts and "x0.16" not in texts and "x2.03" not in texts and "modal.direct" not in texts
    assert "no worse" in texts and "up more than 10% in 4 strata" in texts
    assert l2.live()["limits"]["bullets"] == ["One. Not explained.", "Two."]


def test_void_records_stay_and_are_marked(line):
    line("live", {"t": T.format("2:42"), "kind": "rerun_done", "version": "rel-b", "tried": [{"pass": True}]}, {"t": T.format("6:18"), "kind": "rerun_done", "version": "rel-c", "tried": []})
    line("releases", {"t": T.format("2:42"), "kind": "release_built", "version": "rel-b", "engine_commit": "16c05f0"})
    line("control", {"t": T.format("5:38"), "kind": "records_void", "by": "x", "why": "wrong replay", "what": "the gate behind release rel-b and the rerun_done record of 02:42:00."})
    d = l2.live()
    assert {(e["kind"], e["void"]) for e in d["events"] if e["kind"] in ("rerun_done", "release_built")} == {("rerun_done", True), ("rerun_done", False), ("release_built", True)}
    assert d["void"][0]["why"] == "wrong replay"


def test_a_broken_chain_is_said(line, tmp_path):
    _promoted(line)
    f = tmp_path / "runs" / l2.LINE / "ledger" / "live.jsonl"
    f.write_text(f.read_text().replace("0.55", "0.50"))
    assert l2.live()["chain"]["live"] is False
