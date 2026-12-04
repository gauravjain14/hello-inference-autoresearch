"""Live traffic telemetry: what the HTTP server records about the requests it serves (schema version 1)."""

from __future__ import annotations

import gc
import json
import urllib.request
from pathlib import Path

import pytest
from http_packets import admit_and_wait, ingress
from output_helpers import forward_output
from test_http_lifecycle import running_server

import resin
from resin import BatchPhase, Engine
from resin._resin import _HttpSession

PROMPT_TEXT = "SECRET-PROMPT-7f3a"
OUTPUT_TEXT = "SECRET-OUTPUT-91bc"
CLIENT_ID = "client-secret-id-4d2e"
# The product repository's schema; absent when the engine is checked out alone.
SCHEMA = Path(__file__).resolve().parents[4] / "docs" / "telemetry_schema.json"


class Recipe:
    """Renders a 700-token prompt from the message text, so prompts span two 512-token blocks."""

    tokenizer = None
    stop_token_ids = []

    def render(self, messages, *, tools=(), options=None):
        text = messages[0].content[0].text
        base = 1000 + sum(map(ord, text))
        return resin.recipe.RenderedPrompt([base + index for index in range(700)])

    def create_parser(self, prompt):
        class Parser:
            def feed(self, token_ids):
                return [resin.recipe.TextDelta(OUTPUT_TEXT)]

        return Parser()


class Runner:
    def forward(self, plan):
        return forward_output([3] * plan.num_sequences)


def chat(base, content, *, max_tokens):
    request = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(
            {
                "model": "test",
                "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens,
            }
        ).encode(),
        headers={"Content-Type": "application/json", "X-Request-Id": CLIENT_ID},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read())


def records(folder: Path, stream: str) -> list[dict]:
    lines = []
    for path in sorted((folder / stream).glob(f"{stream}-*.jsonl")):
        lines += [json.loads(line) for line in path.read_text().splitlines()]
    return lines


def of_kind(lines, kind):
    return [line for line in lines if line["kind"] == kind]


def validate(lines):
    jsonschema = pytest.importorskip("jsonschema")
    if not SCHEMA.exists():
        pytest.skip("docs/telemetry_schema.json is in the product repository")
    validator = jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text()))
    for line in lines:
        validator.validate(line)


@pytest.fixture
def telemetry(monkeypatch, tmp_path):
    folder = tmp_path / "telemetry"
    monkeypatch.setenv("RESIN_TELEMETRY_DIR", str(folder))
    monkeypatch.setenv("RESIN_SETTINGS_ID", "candidate-42")
    monkeypatch.setenv("RESIN_ENGINE_COMMIT", "abc1234")
    monkeypatch.setenv("RESIN_TELEMETRY_STEP_EVERY", "1")
    return folder


def test_server_records_each_request_and_sampled_steps_without_text(telemetry):
    with running_server(Runner(), Recipe()) as (_, _, _, _, base, _):
        replies = [chat(base, PROMPT_TEXT, max_tokens=5) for _ in range(3)]
        replies.append(chat(base, "another conversation", max_tokens=1))
    requests = records(telemetry, "requests")
    steps = records(telemetry, "steps")
    validate(requests + steps)

    assert [line["kind"] for line in requests] == ["header", *["request"] * 4, "footer"]
    assert requests[-1]["records"] == 4 and requests[-1]["dropped_total"] == 0
    done = of_kind(requests, "request")
    for record in done:
        assert record["settings_id"] == "candidate-42"
        assert record["engine_commit"] == "abc1234"
        assert record["prompt_tokens"] == 700
        assert len(record["prefix_blocks"]) == 2
        assert record["finish_reason"] == "length"
        assert 0 <= record["queue_s"] <= record["ttft_s"] <= record["e2e_s"]
    assert [record["output_tokens"] for record in done] == [5, 5, 5, 1]
    assert [record["max_tokens"] for record in done] == [5, 5, 5, 1]
    assert done[0]["itl_ms"]["mean"] >= 0 and done[3]["itl_ms"] is None
    # The same prompt three times: the prefix cache and the reuse count see it, the hashes match.
    assert done[0]["reused_prefix_tokens"] == 0
    assert done[1]["reused_prefix_tokens"] == 640
    assert done[1]["prefix_blocks"] == done[0]["prefix_blocks"]
    assert done[3]["prefix_blocks"][0] != done[0]["prefix_blocks"][0]
    assert len({record["request_hash"] for record in done}) == 4
    # Lane Q: the engine's own view at submission. Nothing was seen before the first prompt; a repeat was seen at
    # least as far as the cache could serve it.
    assert all("shared_prefix_tokens" in record for record in done)
    assert done[0]["shared_prefix_tokens"] == 0
    assert all(record["cached_tokens"] <= record["shared_prefix_tokens"] for record in done)

    assert of_kind(
        steps, "step"
    ), "every step is sampled with RESIN_TELEMETRY_STEP_EVERY=1"
    phases = {step["phase"] for step in of_kind(steps, "step")}
    assert {"prefill", "decode"} <= phases
    prefill = next(
        step for step in of_kind(steps, "step") if step["phase"] == "prefill"
    )
    assert prefill["prefill_tokens"] >= 1 and prefill["settings_id"] == "candidate-42"

    written = "".join(
        path.read_text() for path in telemetry.rglob("*") if path.is_file()
    )
    for secret in (
        PROMPT_TEXT,
        OUTPUT_TEXT,
        CLIENT_ID,
        *(reply["id"] for reply in replies),
    ):
        assert secret not in written
    assert "token_ids" not in written
    assert not (telemetry / "content").exists()


def test_content_is_recorded_only_when_turned_on_and_kept_apart(telemetry, monkeypatch):
    monkeypatch.setenv("RESIN_TELEMETRY_CONTENT", "2")
    with running_server(Runner(), Recipe()) as (_, _, _, _, base, _):
        chat(base, PROMPT_TEXT, max_tokens=3)
    (request,) = of_kind(records(telemetry, "requests"), "request")
    content_lines = records(telemetry, "content")
    validate([request, *content_lines])
    (content,) = of_kind(content_lines, "content")
    assert (telemetry / request["content_ref"]).exists()
    assert content["request_hash"] == request["request_hash"]
    base = 1000 + sum(map(ord, PROMPT_TEXT))
    assert content["prompt_token_ids"] == list(range(base, base + 700))
    assert content["output_token_ids"] == [3, 3, 3]
    assert "prompt_token_ids" not in request


def test_files_rotate_and_every_closed_file_has_header_and_footer(
    telemetry, monkeypatch
):
    monkeypatch.setenv("RESIN_TELEMETRY_ROTATE_MB", "0")
    with running_server(Runner(), Recipe()) as (_, _, _, _, base, _):
        for index in range(3):
            chat(base, f"prompt {index}", max_tokens=2)
    files = sorted((telemetry / "requests").iterdir())
    assert [path.suffix for path in files] == [".jsonl"] * 3
    for path in files:
        kinds = [json.loads(line)["kind"] for line in path.read_text().splitlines()]
        assert kinds == ["header", "request", "footer"]


@pytest.mark.parametrize("setting", [{}, {"RESIN_TELEMETRY": "0"}])
def test_nothing_is_recorded_unless_turned_on(monkeypatch, tmp_path, setting):
    folder = tmp_path / "telemetry"
    if setting:
        monkeypatch.setenv("RESIN_TELEMETRY_DIR", str(folder))
    for key, value in setting.items():
        monkeypatch.setenv(key, value)
    with running_server(Runner(), Recipe()) as (_, _, _, _, base, _):
        chat(base, PROMPT_TEXT, max_tokens=2)
    assert not folder.exists()


def test_request_log_goes_through_the_writer_without_client_ids(monkeypatch, tmp_path):
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("RESIN_REQUEST_LOG", str(log))
    with running_server(Runner(), Recipe()) as (_, _, _, _, base, _):
        chat(base, PROMPT_TEXT, max_tokens=2)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [line["event"] for line in lines] == ["admit", "finish"]
    assert lines[0]["request_id"] == lines[1]["request_id"]
    assert lines[1]["ttft_ms"] is not None
    assert CLIENT_ID not in log.read_text()
    assert all(
        "http_id" not in line and "client_request_id" not in line for line in lines
    )


def test_replica_sessions_record_their_replica_and_aborted_requests(telemetry):
    class Spec:
        runner_config = resin.RunnerConfig(max_accepted_per_step=40)

        def forward(self, plan):
            return forward_output(
                [1] if plan.phase == BatchPhase.PREFILL else [[2] * 40]
            )

    def admission(request_id, limit):
        return ingress(
            [
                {
                    "id": request_id,
                    "model": "test",
                    "messages": [{"role": "user", "content": "x"}],
                    "tools": [],
                    "max_output_tokens": limit,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": None,
                    "seed": None,
                    "logprobs": False,
                    "top_logprobs": 0,
                    "prompt_logprobs": False,
                    "routed_dp_rank": None,
                    "stop": [],
                    "reasoning_effort": None,
                    "extra": {},
                }
            ]
        )

    engine = Engine(Spec())
    session = _HttpSession(engine, Recipe(), model="test", replica=2)
    admit_and_wait(session, admission("spec", 81))
    while engine.has_work():
        session.process(engine.step())
    admit_and_wait(session, admission("gone", 1000))
    session.process(engine.step())
    session.admit(ingress(canceled=["gone"]))
    session.close()
    del session
    gc.collect()
    engine.close()

    requests = records(telemetry, "requests")
    validate(requests)
    finished = {
        record["output_tokens"]: record for record in of_kind(requests, "request")
    }
    assert all(record["replica"] == 2 for record in requests if "replica" in record)
    spec = finished[81]
    assert spec["finish_reason"] == "length"
    # One prefill token, then two steps of 40: each step's tokens share that step's gap.
    assert spec["itl_ms"]["p50"] >= 0 and spec["itl_ms"]["max"] >= spec["itl_ms"]["p50"]
    (gone,) = [
        record for record in finished.values() if record["finish_reason"] == "abort"
    ]
    assert gone["output_tokens"] == 1
