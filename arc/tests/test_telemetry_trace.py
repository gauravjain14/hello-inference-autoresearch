"""Live traffic records -> aiperf mooncake_trace rows (arc/telemetry_trace.py). CPU only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arc.telemetry_trace import RAW_PREFIX, parent_of, to_trace

ROOT = Path(__file__).resolve().parents[2]
# aiperf's MooncakeTrace fields (third_party/agentx-harness/src/aiperf/dataset/loader/models.py)
MOONCAKE_FIELDS = {"type", "input_length", "text_input", "messages", "tools", "payload", "assistant_responses",
                   "output_length", "hash_ids", "timestamp", "delay", "session_id", "extra"}
INPUT_MODES = ("input_length", "text_input", "messages", "payload")


def record(name: str, arrived: float, blocks: list[str], *, parent: str | None = None, session: str | None = None,
           prompt: int = 700, output: int = 4, e2e: float = 2.0) -> dict:
    h = f"{name:0>16}"
    return {"kind": "request", "v": 1, "settings_id": "candidate-42", "engine_commit": "abc1234", "replica": 0,
            "request_hash": h, "session_hash": f"{session or name:0>16}", "parent_hash": parent and f"{parent:0>16}",
            "arrived_at": arrived, "prompt_tokens": prompt, "cached_tokens": 0, "reused_prefix_tokens": 0,
            "prefix_blocks": blocks, "output_tokens": output, "max_tokens": output, "finish_reason": "length",
            "queue_s": 0.01, "ttft_s": 0.2, "e2e_s": e2e, "itl_ms": {"mean": 20.0, "p50": 20.0, "p90": 25.0, "max": 30.0},
            "in_flight_at_arrival": 0}


def conversation() -> list[dict]:
    system = "aa" * 8
    return [
        record("a1", 100.0, [system, "a1" * 8]),
        record("b1", 101.0, [system, "b1" * 8], output=9),
        record("a2", 105.0, [system, "a1" * 8, "a2" * 8], parent="a1", session="a1", prompt=1100),
        record("a3", 110.0, [system, "a1" * 8, "a2" * 8], parent="a2", session="a1", prompt=1200),
    ]


def check_rows(rows: list[dict]) -> None:
    for row in rows:
        assert set(row) <= MOONCAKE_FIELDS, set(row) - MOONCAKE_FIELDS
        assert sum(mode in row for mode in INPUT_MODES) == 1
        assert ("timestamp" in row) != ("delay" in row)


def test_records_become_closed_loop_sessions_with_shared_hash_ids():
    records = conversation()
    rows = to_trace(list(reversed(records)))  # any order in, arrival order out
    check_rows(rows)
    assert [row["session_id"] for row in rows] == [f"{s:0>16}" for s in ("a1", "b1", "a1", "a1")]
    assert rows[0]["timestamp"] == 0.0 and rows[1]["timestamp"] == 1000.0
    # think time: a2 arrived 3 s after a1 finished (100 + 2), a3 3 s after a2 finished (105 + 2)
    assert rows[2]["delay"] == 3000.0 and rows[3]["delay"] == 3000.0
    assert [row["hash_ids"] for row in rows] == [[0, 1], [0, 2], [0, 1, 3], [0, 1, 3]]
    assert [(row["input_length"], row["output_length"]) for row in rows] == [(700, 4), (700, 9), (1100, 4),
                                                                           (1200, 4)]
    assert parent_of(records)[f"{'a2':0>16}"] == f"{'a1':0>16}"


def test_a_window_that_starts_mid_conversation_times_its_first_turn():
    rows = to_trace(conversation()[2:], t0=100.0)
    check_rows(rows)
    assert rows[0]["timestamp"] == 5000.0, "a2's parent is outside the window"
    assert rows[1]["delay"] == 3000.0


def test_recorded_content_replays_the_exact_prompt_ids():
    records = conversation()[:2]
    content = {records[0]["request_hash"]: {"kind": "content", "v": 1, "request_hash": records[0]["request_hash"],
                                            "arrived_at": 100.0, "prompt_token_ids": [5, 6, 7]}}
    rows = to_trace(records, content=content, model="deepseek-ai/DeepSeek-V4.1-Flash")
    check_rows(rows)
    payload = rows[0]["payload"]
    assert payload["model"] == "deepseek-ai/DeepSeek-V4.1-Flash" and payload["max_tokens"] == 4
    message = payload["messages"][0]["content"]
    assert message.startswith(RAW_PREFIX) and json.loads(message[len(RAW_PREFIX):]) == [5, 6, 7]
    assert "hash_ids" in rows[1], "requests without content stay text-free"


def test_raw_prefix_matches_the_engine_recipe():
    source = (ROOT / "infra" / "h200" / "arc_v41_proxy.py").read_text()
    assert f'RAW_PREFIX = "{RAW_PREFIX}"' in source


def test_fixture_records_follow_the_published_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "docs" / "telemetry_schema.json").read_text())
    for r in conversation():
        jsonschema.validate(r, schema)
    assert to_trace([]) == []


def test_warm_up_replays_the_context_of_conversations_the_window_cut():
    a2, a3 = conversation()[2:]
    a2["reused_prefix_tokens"] = 1000  # the engine had seen a1's prompt: one whole 512-token block of it
    rows = to_trace([a2, a3], t0=100.0, warm_ms=60_000.0)
    check_rows(rows)
    warm, first, second = rows
    assert warm == {"session_id": f"warm-{'a1':0>16}", "timestamp": 0.0, "input_length": 512, "output_length": 1,
                    "hash_ids": [0]}
    assert first["timestamp"] == 65_000.0 and first["hash_ids"][0] == 0, "the real turns move by warm_ms"
    assert second["delay"] == 3000.0
    assert to_trace([a2, a3], t0=100.0)[0]["timestamp"] == 5000.0, "no warm-up unless asked"
    assert len(to_trace(conversation(), warm_ms=60_000.0)) == 4, "nothing was cut"
