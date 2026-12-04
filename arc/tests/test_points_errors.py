"""AgentX point accounting: errors count in the measured phase only, as aiperf and InferenceX count them; warmup errors
are kept, labelled, on every engine alike."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "launcher"))

import points  # noqa: E402

EMPTY = {"type": "InvalidInferenceResultError", "message": "No responses with actual content were received"}


def _record(phase: str | None, error: dict | str | None = None, start: int = 10**9) -> dict:
    meta = {"request_start_ns": start, "request_end_ns": start + 10**9}
    if phase is not None:
        meta["benchmark_phase"] = phase
    rec = {"metadata": meta,
           "metrics": {"time_to_first_token": {"value": 100.0}, "inter_token_latency": {"value": 10.0},
                       "input_sequence_length": {"value": 1000}, "output_sequence_length": {"value": 50}}}
    if error:
        rec["error"] = error
    return rec


def _write(tmp_path: Path, records: list[dict]) -> Path:
    d = tmp_path / "aiperf_artifacts"
    d.mkdir()
    (d / "profile_export.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return d


def test_warmup_errors_are_labelled_and_do_not_invalidate_the_point(tmp_path):
    d = _write(tmp_path, [_record("warmup", EMPTY)] * 4 + [_record("profiling", start=(i + 1) * 10**9)
                                                           for i in range(100)])
    recs, acc = points.load_records(d / "profile_export.jsonl")
    assert (len(recs), acc["errors"], acc["warmup_errors"]) == (100, 0, 4)
    assert acc["warmup_error_kinds"] == {"InvalidInferenceResultError": 4}
    pt = points.point(d, engine="any", conc=2, gpus=1, mode="fast", duration_s=1200)
    assert pt["valid"] and pt["errors"] == 0 and pt["warmup_errors"] == 4


def test_measured_errors_still_invalidate_the_point(tmp_path):
    d = _write(tmp_path, [_record("profiling", EMPTY)] * 2 + [_record("profiling")] * 100)
    recs, acc = points.load_records(d / "profile_export.jsonl")
    assert (len(recs), acc["errors"], acc["warmup_errors"]) == (100, 2, 0)
    assert acc["error_kinds"] == {"InvalidInferenceResultError": 2}


def test_records_without_a_phase_and_mixed_phases_count_as_measured(tmp_path):
    records = ([_record(None, "HTTP 500: server error")] + [_record("warmup", "HTTP 500: server error")]
               + [_record("profiling", {"code": 500}) for _ in range(2)] + [_record("profiling")] * 100)
    d = _write(tmp_path, records)
    recs, acc = points.load_records(d / "profile_export.jsonl")
    assert (len(recs), acc["errors"], acc["warmup_errors"]) == (100, 3, 1)
    assert acc["error_kinds"] == {"HTTP 500": 1, '{"code"': 2} and acc["warmup_error_kinds"] == {"HTTP 500": 1}
    # 3 of 103 measured requests failed: valid by the harness's own rule (InferenceX allows 10%, run.py:31). This line
    # used to assert our own 1% rule, which was wrong (correction record, 2026-12-03).
    assert points.point(d, engine="any", conc=2, gpus=1, mode="fast", duration_s=1200)["valid"]
    (tmp_path / "worse").mkdir()
    worse = _write(tmp_path / "worse", [_record("profiling", {"code": 500}) for _ in range(12)] + [_record("profiling")] * 100)
    assert not points.point(worse, engine="any", conc=2, gpus=1, mode="fast", duration_s=1200)["valid"]  # 12 of 112
