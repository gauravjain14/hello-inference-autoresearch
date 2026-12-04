"""What the reference server reports, never how it serves (arc/fixed_benchmark.observe_args), and vLLM's per-request
spans received and decoded in the job's container (infra/launcher/vllm_app._OtlpReceiver)."""
from __future__ import annotations

import json
import socket
import struct
import urllib.request

import pytest

from arc import fixed_benchmark as fb


def test_observation_flags_follow_the_frontend():
    args, env = fb.observe_args({"VLLM_USE_RUST_FRONTEND": "1"})
    assert args == ["--enable-prompt-tokens-details"] and env == {}  # the Rust frontend has no per-request spans
    args, env = fb.observe_args({})
    assert args == ["--enable-prompt-tokens-details", "--otlp-traces-endpoint", fb.OTLP_URL]
    assert env == {"OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/protobuf"}


def test_scored_loads_carry_no_observation_flags_until_their_overhead_is_measured():
    srv = fb.reference_server("deepseek-ai/DeepSeek-V4.1-Flash", 16, "fixed")
    assert srv["observe_only"] == {"args": [], "env": {}} and "--enable-prompt-tokens-details" not in srv["serve_args"]


def test_the_recipe_is_untouched_and_the_additions_are_named():
    srv = fb.reference_server("deepseek-ai/DeepSeek-V4.1-Flash", 16, "fixed", capture=True)
    obs = srv["observe_only"]["args"]
    assert srv["serve_args"][-len(obs):] == obs and srv["serve_args"][:len(fb.DSV41_ARGS)] == fb.DSV41_ARGS
    assert not fb.check_serve_args("deepseek-ai/DeepSeek-V4.1-Flash", "fixed", srv["serve_args"])  # the lock still holds


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_spans_are_kept_as_they_arrive_and_decoded_at_the_end(tmp_path, monkeypatch):
    pb = pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
    from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Span
    monkeypatch.setenv("ARC_JOB_GPU", "H200:1")
    from infra.launcher import vllm_app
    port = _free_port()
    rx = vllm_app._OtlpReceiver(str(tmp_path / "otlp_spans.bin"), port)
    span = Span(name="llm_request", start_time_unix_nano=10, end_time_unix_nano=20, attributes=[
        KeyValue(key="gen_ai.latency.time_in_queue", value=AnyValue(double_value=0.25)),
        KeyValue(key="gen_ai.request.id", value=AnyValue(string_value="req-1"))])
    body = pb.ExportTraceServiceRequest(resource_spans=[ResourceSpans(scope_spans=[ScopeSpans(spans=[span])])])
    for _ in range(2):
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/traces", data=body.SerializeToString(),
                                                      headers={"Content-Type": "application/x-protobuf"}), timeout=10)
    got = rx.close(str(tmp_path / "spans.jsonl"))
    assert got == {"exports": 2, "spans": 2, "raw": "otlp_spans.bin", "error": None}
    rows = [json.loads(x) for x in (tmp_path / "spans.jsonl").read_text().splitlines()]
    assert rows[0]["attributes"] == {"gen_ai.latency.time_in_queue": 0.25, "gen_ai.request.id": "req-1"}
    raw = (tmp_path / "otlp_spans.bin").read_bytes()
    assert struct.unpack("<I", raw[:4])[0] == len(body.SerializeToString())  # kept as it came, length-prefixed
