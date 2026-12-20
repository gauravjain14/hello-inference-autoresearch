from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request

import pytest
from output_helpers import forward_output

import resin
from resin import Engine
from resin._resin import _HttpSession
from resin.recipe import TextDelta
from resin.server import HttpServer


class _CountingRunner:
    """Emits ascending token ids; supports speculative multi-token steps when draft_tokens > 0."""

    def __init__(self, *, tokens_per_step: int = 1, eos_id: int | None = None):
        self._tokens_per_step = tokens_per_step
        self._eos_id = eos_id
        self.runner_config = resin.RunnerConfig(max_accepted_per_step=tokens_per_step)

    def forward(self, plan):
        if plan.phase == resin.BatchPhase.PREFILL:
            return forward_output(
                [
                    plan.token_ids[end - 1] + 1
                    for _, end in map(plan.token_range, range(plan.num_sequences))
                ]
            )
        rows = []
        for idx in range(plan.num_sequences):
            _, end = plan.token_range(idx)
            base = int(plan.token_ids[end - 1])
            seq = []
            for offset in range(1, self._tokens_per_step + 1):
                tok = base + offset
                seq.append(tok)
                if self._eos_id is not None and tok == self._eos_id:
                    break
            rows.append(seq)
        return forward_output(rows)


class _RecordingParser:
    def __init__(self, *, delay_s: float = 0.0, feed_calls: list[list[int]] | None = None):
        self._delay_s = delay_s
        self._feed_calls = feed_calls

    def feed(self, token_ids):
        batch = [int(x) for x in token_ids]
        if self._feed_calls is not None:
            self._feed_calls.append(batch)
        if self._delay_s > 0.0:
            time.sleep(self._delay_s)
        return [TextDelta("".join(f"[{tid}]" for tid in batch))]

    def finish(self, reason):
        return []


class _RecordingRecipe:
    tokenizer = None
    stop_token_ids = []

    def __init__(self, *, slow_delay_s: float = 0.0):
        self._slow_delay_s = slow_delay_s
        self.feed_calls: list[list[int]] = []

    def render(self, messages, *, tools=(), options=None):
        content = messages[0].content
        text = "".join(getattr(part, "text", str(part)) for part in content) if not isinstance(content, str) else content
        is_slow = "SLOW" in text
        return resin.recipe.RenderedPrompt([100 if is_slow else 1])

    def create_parser(self, prompt):
        delay = self._slow_delay_s if prompt.token_ids[0] == 100 else 0.0
        return _RecordingParser(delay_s=delay, feed_calls=self.feed_calls)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_health(port: int, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1):
                return
        except OSError:
            time.sleep(0.02)
    raise TimeoutError(f"server on port {port} did not become healthy")


def _chat_completion(port: int, prompt: str, *, max_tokens: int, stop: list[str] | None = None) -> dict:
    payload: dict = {
        "model": "test",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": False,
    }
    if stop is not None:
        payload["stop"] = stop
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_async_output_flag_default_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RESIN_HTTP_ASYNC_OUTPUT", raising=False)
    with Engine(_CountingRunner()) as engine:
        server = HttpServer(engine, recipe=_RecordingRecipe(), model="test")
        assert server._native.async_output is False
        session = _HttpSession(engine, _RecordingRecipe())
        assert session.async_output is False
        session.close()

    monkeypatch.setenv("RESIN_HTTP_ASYNC_OUTPUT", "1")
    with Engine(_CountingRunner()) as engine:
        server = HttpServer(engine, recipe=_RecordingRecipe(), model="test")
        assert server._native.async_output is True
        session = _HttpSession(engine, _RecordingRecipe())
        assert session.async_output is True
        session.close()

    monkeypatch.setenv("RESIN_HTTP_ASYNC_OUTPUT", "invalid")
    with Engine(_CountingRunner()) as engine:
        with pytest.raises(ValueError, match="RESIN_HTTP_ASYNC_OUTPUT"):
            HttpServer(engine, recipe=_RecordingRecipe(), model="test")
        with pytest.raises(ValueError, match="RESIN_HTTP_ASYNC_OUTPUT"):
            _HttpSession(engine, _RecordingRecipe())


def test_async_output_batches_multi_token_steps_with_exact_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outputs = {}
    calls = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("RESIN_HTTP_ASYNC_OUTPUT", flag)
        recipe = _RecordingRecipe()
        port = _free_port()
        with Engine(_CountingRunner(tokens_per_step=3)) as engine:
            server = HttpServer(engine, recipe=recipe, model="test")
            thread = threading.Thread(
                target=server.serve, kwargs={"host": "127.0.0.1", "port": port}, daemon=True
            )
            thread.start()
            try:
                _wait_health(port)
                result = _chat_completion(port, "hello", max_tokens=7)
                outputs[flag] = result["choices"][0]["message"]["content"]
                calls[flag] = list(recipe.feed_calls)
            finally:
                server.shutdown()
                thread.join(timeout=10)
    assert outputs["1"] == outputs["0"]
    assert len(calls["0"]) == 7
    assert len(calls["1"]) < len(calls["0"])
    assert any(len(batch) > 1 for batch in calls["1"])


def test_async_output_does_not_head_of_line_block_fast_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RESIN_HTTP_ASYNC_OUTPUT", "1")
    recipe = _RecordingRecipe(slow_delay_s=0.15)
    port = _free_port()
    with Engine(_CountingRunner(tokens_per_step=1)) as engine:
        server = HttpServer(engine, recipe=recipe, model="test")
        thread = threading.Thread(
            target=server.serve, kwargs={"host": "127.0.0.1", "port": port}, daemon=True
        )
        thread.start()
        try:
            _wait_health(port)
            slow_result: dict = {}

            def run_slow() -> None:
                slow_result["resp"] = _chat_completion(port, "SLOW", max_tokens=6)

            slow_thread = threading.Thread(target=run_slow)
            slow_thread.start()
            time.sleep(0.05)

            t0 = time.monotonic()
            fast = _chat_completion(port, "fast", max_tokens=4)
            fast_elapsed = time.monotonic() - t0
            slow_thread.join(timeout=15)

            assert fast["choices"][0]["message"]["content"] == "[2][3][4][5]"
            assert slow_result["resp"]["choices"][0]["message"]["content"] == "[101][102][103][104][105][106]"
            # Slow parser takes >= 0.90 s synchronously across 6 tokens; fast request must not wait for it.
            assert fast_elapsed < 0.45
        finally:
            server.shutdown()
            thread.join(timeout=10)


def test_async_output_honors_stop_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESIN_HTTP_ASYNC_OUTPUT", "1")
    recipe = _RecordingRecipe()
    port = _free_port()
    with Engine(_CountingRunner(tokens_per_step=2)) as engine:
        server = HttpServer(engine, recipe=recipe, model="test")
        thread = threading.Thread(
            target=server.serve, kwargs={"host": "127.0.0.1", "port": port}, daemon=True
        )
        thread.start()
        try:
            _wait_health(port)
            result = _chat_completion(port, "hello", max_tokens=10, stop=["[4]"])
            assert result["choices"][0]["message"]["content"] == "[2][3]"
            assert result["choices"][0]["finish_reason"] == "stop"
        finally:
            server.shutdown()
            thread.join(timeout=10)


def test_async_output_paces_slow_parser_into_coalesced_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RESIN_HTTP_ASYNC_OUTPUT", "1")
    recipe = _RecordingRecipe(slow_delay_s=0.015)
    port = _free_port()
    with Engine(_CountingRunner(tokens_per_step=1)) as engine:
        server = HttpServer(engine, recipe=recipe, model="test")
        thread = threading.Thread(
            target=server.serve, kwargs={"host": "127.0.0.1", "port": port}, daemon=True
        )
        thread.start()
        try:
            _wait_health(port)
            result = _chat_completion(port, "SLOW", max_tokens=20)
            expected = "".join(f"[{tid}]" for tid in range(101, 121))
            assert result["choices"][0]["message"]["content"] == expected
            # Adaptive pacing must coalesce tokens rather than invoking feed once per token.
            assert len(recipe.feed_calls) < 10
        finally:
            server.shutdown()
            thread.join(timeout=10)


def test_routed_custom_parser_stays_thread_affine_under_async_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from resin._resin import _HttpIngress
    from resin.server.local import LocalHttpCoordinator

    monkeypatch.setenv("RESIN_HTTP_ASYNC_OUTPUT", "1")
    threads: dict[str, list[int]] = {"create": [], "feed": []}

    class _ThreadAffineParser:
        def feed(self, token_ids):
            threads["feed"].append(threading.get_ident())
            return [TextDelta("".join(f"[{int(x)}]" for x in token_ids))]

        def finish(self, reason):
            return []

    class _ThreadAffineRecipe:
        tokenizer = None
        stop_token_ids = []

        def render(self, messages, *, tools=(), options=None):
            return resin.recipe.RenderedPrompt([1])

        def create_parser(self, prompt):
            threads["create"].append(threading.get_ident())
            return _ThreadAffineParser()

    class _LocalAdapter:
        def __init__(self, inner):
            self.local = inner

        def has_work(self):
            return self.local.has_work()

        def step(self):
            return self.local.step()

        def close(self):
            self.local.close()

    with Engine(_CountingRunner(tokens_per_step=1)) as engine:
        coord = LocalHttpCoordinator(_LocalAdapter(engine), _ThreadAffineRecipe(), model="test")
        assert coord.session.async_output is True
        ingress = _HttpIngress.from_bytes(
            json.dumps(
                {
                    "requests": [
                        {
                            "id": "req-1",
                            "model": "test",
                            "messages": [{"role": "user", "content": "hi"}],
                            "tools": [],
                            "max_output_tokens": 3,
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "top_k": None,
                            "seed": None,
                            "logprobs": False,
                            "top_logprobs": 0,
                            "prompt_logprobs": False,
                            "routed_dp_rank": 0,
                            "stop": [],
                            "reasoning_effort": None,
                            "extra": {},
                        }
                    ]
                }
            ).encode("utf-8")
        )
        coord.round(ingress)
        deadline = time.monotonic() + 5.0
        while not threads["feed"] and time.monotonic() < deadline:
            coord.round(_HttpIngress())
            time.sleep(0.005)
        for _ in range(5):
            coord.round(_HttpIngress())
        coord.close()

    assert threads["create"] and threads["feed"]
    assert set(threads["feed"]) == set(threads["create"])


class _BlockingNativeTokenizer:
    """Minimal Python tokenizer for get_native_recipe('qwen3_5', ...) that pauses once in decode()."""

    _SPECIAL = {
        "<|im_start|>": 1000,
        "<|im_end|>": 1001,
        "<|endoftext|>": 1002,
        "<think>": 1003,
        "</think>": 1004,
        "<tool_call>": 1005,
        "</tool_call>": 1006,
    }
    _REV = {v: k for k, v in _SPECIAL.items()}

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self._block_next = True
        self._lock = threading.Lock()

    def token_to_id(self, token: str) -> int:
        return self._SPECIAL[token]

    def id_to_token(self, token_id: int) -> str:
        return self._REV[token_id]

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if not text:
            return []
        return [10 + (ord(ch) % 50) for ch in text]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        should_block = False
        with self._lock:
            if self._block_next:
                self._block_next = False
                should_block = True
        if should_block:
            self.entered.set()
            assert self.release.wait(timeout=5.0), "test did not release blocked decoder"
        return "".join(f"[{int(tid)}]" for tid in ids)


def _buffered_request_payload(req_id: str, *, max_output_tokens: int) -> dict:
    return {
        "id": req_id,
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [],
        "max_output_tokens": max_output_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": None,
        "seed": None,
        "logprobs": False,
        "top_logprobs": 0,
        "prompt_logprobs": False,
        "routed_dp_rank": 0,
        "stop": [],
        "reasoning_effort": None,
        "extra": {},
    }


def _decode_packet(packet) -> dict:
    raw = packet.to_bytes()
    return json.loads(raw.decode("utf-8")) if raw else {}


def test_async_output_cancel_mid_parse_defers_release_and_blocks_stale_events(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    from resin._resin import _HttpIngress, get_native_recipe

    req_log = tmp_path / "req_log.jsonl"
    telemetry_dir = tmp_path / "telemetry"
    monkeypatch.setenv("RESIN_HTTP_ASYNC_OUTPUT", "1")
    monkeypatch.setenv("RESIN_REQUEST_LOG", str(req_log))
    monkeypatch.setenv("RESIN_TELEMETRY_DIR", str(telemetry_dir))

    tokenizer = _BlockingNativeTokenizer()
    recipe = get_native_recipe("qwen3_5", tokenizer, stop_token_ids=[])

    with Engine(_CountingRunner(tokens_per_step=1)) as engine:
        session = _HttpSession(engine, recipe, emit_first_token=True, model="test")
        assert session.async_output is True

        # Admit a 1-token request so the engine completes immediately and hands the
        # finishing token to the async worker; the worker pauses mid-parse inside decode().
        admit_ingress = _HttpIngress.from_bytes(
            json.dumps({"requests": [_buffered_request_payload("req-reuse", max_output_tokens=1)]}).encode("utf-8")
        )
        session.admit(admit_ingress, rank=0)

        deadline = time.monotonic() + 5.0
        while not tokenizer.entered.is_set() and time.monotonic() < deadline:
            session.admit(_HttpIngress(), rank=0)
            events = engine.step() if engine.has_work() else []
            session.process(events)
            time.sleep(0.005)
        assert tokenizer.entered.is_set(), "async worker never entered decode()"

        # Cancel while the worker is still blocked mid-parse.
        cancel_ingress = _HttpIngress.from_bytes(json.dumps({"canceled": ["req-reuse"]}).encode("utf-8"))
        session.admit(cancel_ingress, rank=0)
        mid_packet = _decode_packet(session.process([]))
        assert "req-reuse" not in mid_packet.get("released", [])
        assert not [
            ev for rid, ev in mid_packet.get("events", []) if rid == "req-reuse" and ev.get("type") != "started"
        ]

        # Duplicate-id tracking must hold until WorkerDone confirms the worker exited.
        dup_ingress = _HttpIngress.from_bytes(
            json.dumps({"requests": [_buffered_request_payload("req-reuse", max_output_tokens=2)]}).encode("utf-8")
        )
        with pytest.raises(ValueError, match="duplicate HTTP request id"):
            session.admit(dup_ingress, rank=0)

        # Release the worker; it must observe inbox.canceled, emit zero events, and then release req-reuse.
        tokenizer.release.set()
        released_ids: list[str] = []
        post_cancel_events: list[dict] = []
        deadline = time.monotonic() + 5.0
        while "req-reuse" not in released_ids and time.monotonic() < deadline:
            pkt = _decode_packet(session.process([]))
            released_ids.extend(pkt.get("released", []))
            for rid, ev in pkt.get("events", []):
                if rid == "req-reuse":
                    post_cancel_events.append(ev)
            time.sleep(0.005)
        assert "req-reuse" in released_ids
        assert post_cancel_events == []

        # Reusing the same http_id now succeeds and receives only the new request's events.
        reuse_ingress = _HttpIngress.from_bytes(
            json.dumps({"requests": [_buffered_request_payload("req-reuse", max_output_tokens=2)]}).encode("utf-8")
        )
        session.admit(reuse_ingress, rank=0)
        reused_events: list[dict] = []
        deadline = time.monotonic() + 5.0
        while not any(ev.get("type") == "finished" for ev in reused_events) and time.monotonic() < deadline:
            session.admit(_HttpIngress(), rank=0)
            events = engine.step() if engine.has_work() else []
            pkt = _decode_packet(session.process(events))
            for rid, ev in pkt.get("events", []):
                if rid == "req-reuse":
                    reused_events.append(ev)
            time.sleep(0.005)
        finished_events = [ev for ev in reused_events if ev.get("type") == "finished"]
        assert len(finished_events) == 1
        assert finished_events[0]["data"]["output_tokens"] == 2
        session.close()

    log_entries = [json.loads(line) for line in req_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert sum(1 for entry in log_entries if entry.get("event") == "admit") == 2
    assert sum(1 for entry in log_entries if entry.get("event") == "finish") == 1

    telemetry_records = []
    for path in telemetry_dir.rglob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("kind") == "request":
                telemetry_records.append(rec)
    assert sorted(rec["finish_reason"] for rec in telemetry_records) == ["abort", "length"]


def test_async_output_close_mid_parse_aborts_without_finish_log(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    from resin._resin import _HttpIngress, get_native_recipe

    req_log = tmp_path / "close_req_log.jsonl"
    monkeypatch.setenv("RESIN_HTTP_ASYNC_OUTPUT", "1")
    monkeypatch.setenv("RESIN_REQUEST_LOG", str(req_log))

    tokenizer = _BlockingNativeTokenizer()
    recipe = get_native_recipe("qwen3_5", tokenizer, stop_token_ids=[])

    with Engine(_CountingRunner(tokens_per_step=1)) as engine:
        session = _HttpSession(engine, recipe, emit_first_token=True, model="test")
        admit_ingress = _HttpIngress.from_bytes(
            json.dumps({"requests": [_buffered_request_payload("req-close", max_output_tokens=1)]}).encode("utf-8")
        )
        session.admit(admit_ingress, rank=0)

        deadline = time.monotonic() + 5.0
        while not tokenizer.entered.is_set() and time.monotonic() < deadline:
            session.admit(_HttpIngress(), rank=0)
            events = engine.step() if engine.has_work() else []
            session.process(events)
            time.sleep(0.005)
        assert tokenizer.entered.is_set(), "async worker never entered decode()"

        close_error: list[BaseException] = []

        def _do_close() -> None:
            try:
                session.close()
            except BaseException as exc:  # pragma: no cover - surfaced below
                close_error.append(exc)

        closer = threading.Thread(target=_do_close)
        closer.start()
        time.sleep(0.05)
        tokenizer.release.set()
        closer.join(timeout=10.0)
        assert not closer.is_alive(), "session.close() hung waiting on async worker"
        assert not close_error

    log_entries = [json.loads(line) for line in req_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert sum(1 for entry in log_entries if entry.get("event") == "admit") == 1
    assert sum(1 for entry in log_entries if entry.get("event") == "finish") == 0


