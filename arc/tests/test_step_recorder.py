"""The per-step recorder (infra/launcher/step_recorder.py) on a stand-in runner: every plan the engine hands the runner
becomes one line, through forward and through enqueue/result, with its own cost measured; it never breaks a step."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))
import step_recorder as sr  # noqa: E402


def _plan(phase, ids, qlen, ctx):
    ptr = np.concatenate([[0], np.cumsum(qlen)]).astype(np.uint32)
    return SimpleNamespace(phase=phase, sequence_ids=np.array(ids, dtype=np.uint64), token_indptr=ptr,
                           context_lengths=np.array(ctx, dtype=np.uint32))


class Runner:
    def __init__(self):
        self.released = []

    def _run(self, plan):
        time.sleep(0.002)
        return SimpleNamespace(token_indptr=np.array([0, *np.cumsum([3] * len(plan.sequence_ids))]))

    def forward(self, plan):
        return self._run(plan)

    def enqueue(self, plan):
        runner = self

        class Pending:
            feedback = "fb"

            def result(self):
                return runner._run(plan)
        return Pending()

    def release(self, ids):
        self.released.extend(ids)


def test_every_step_is_one_line_with_its_shape_and_its_own_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "WRITE_S", 0.05)
    r = Runner()
    rec = sr.start(str(tmp_path), 0, r)  # no torch loaded here: no GPU events, said by the summary
    r.forward(_plan("BatchPhase.PREFILL", [7], [2048], [0]))
    pending = r.enqueue(_plan("BatchPhase.MIXED", [7, 8], [1, 512], [2048, 100]))
    assert pending.feedback == "fb"
    pending.result()
    r.release([7])
    r.forward(_plan("BatchPhase.DECODE", [8], [6], [612]))
    s = rec.close()
    lines = [json.loads(x) for x in (tmp_path / "steps-rank0.jsonl").read_text().splitlines()]
    assert [x["phase"] for x in lines] == ["PREFILL", "MIXED", "DECODE"]
    assert lines[1] == {**lines[1], "ids": [7, 8], "qlen": [1, 512], "ctx": [2048, 100], "out": [3, 3], "rows": 2}
    assert lines[2]["rel"] == [7] and r.released == [7] and all(x["host_ms"] >= 2 for x in lines)
    assert s["steps"] == 3 and s["dropped"] == 0 and s["hot_path_us"]["mean"] > 0 and s["gpu_events"] is False
    assert json.loads((tmp_path / "steps-rank0.summary.json").read_text())["steps"] == 3


def test_a_plan_the_recorder_cannot_read_still_runs(tmp_path):
    r = Runner()
    rec = sr.start(str(tmp_path), 1, r)
    out = r.forward(SimpleNamespace(sequence_ids=[1]))  # no phase, no indptr: the step runs, nothing is recorded
    assert out.token_indptr is not None and rec.close()["steps"] == 0


def test_the_engine_s_own_records_are_switched_on_per_rank(tmp_path):
    env = sr.capture_env(str(tmp_path), 2)
    assert env["RESIN_REQUEST_LOG"].endswith("requests-rank2.jsonl") and env["RESIN_TELEMETRY_STEP_EVERY"] == "1"
    assert env["RESIN_TELEMETRY_SLOW_STEP_MS"] == "0" and env["RESIN_TELEMETRY_DIR"].endswith("telemetry-rank2")


def test_switched_off_it_only_calls_through_and_on_again_it_records(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "WRITE_S", 0.05)
    r = Runner()
    rec = sr.start(str(tmp_path), 0, r)
    sr.switch(False)
    out = r.forward(_plan("BatchPhase.DECODE", [8], [6], [612]))
    pending = r.enqueue(_plan("BatchPhase.DECODE", [8], [6], [618]))
    assert type(pending).__name__ == "Pending" and out.token_indptr is not None  # the runner's own objects, untouched
    pending.result()
    r.release([8])
    sr.switch(True)
    r.forward(_plan("BatchPhase.DECODE", [9], [6], [100]))
    s = rec.close()
    lines = [json.loads(x) for x in (tmp_path / "steps-rank0.jsonl").read_text().splitlines()]
    assert s["steps"] == 1 and [x["ids"] for x in lines] == [[9]] and "rel" not in lines[0] and r.released == [8]
