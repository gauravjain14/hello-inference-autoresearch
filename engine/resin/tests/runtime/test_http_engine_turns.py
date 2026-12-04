"""One engine driven by decode turns (resin.backend.decode_turns.EngineTurns, a named setting's decode_turns on one GPU)
is served by the native HTTP frontend: the server steps it through a one-replica coordinator (resin.server.local), so the
driver picks each step's phase. Before this, HttpServer refused the driver ("'EngineTurns' object is not an instance of
'Engine'", run fixed-resin-release-combined-c16, app ap-YzZDVlVGxJP4rpqXaQmY5S, 2026-12-03)."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from output_helpers import forward_output

import resin
from resin import BatchPhase, Engine
from resin.backend.decode_turns import DecodeTurns, EngineTurns
from resin.recipe import RenderedPrompt
from resin.server import HttpServer
from resin.server.local import LocalHttpCoordinator


class Recipe:
    tokenizer = None
    stop_token_ids = []

    def render(self, messages, *, tools=(), options=None):
        return RenderedPrompt([2] * len(messages[0].content[0].text))

    def create_parser(self, prompt):
        class Parser:
            def feed(self, token_ids):
                return [resin.recipe.TextDelta("ok")]

        return Parser()


class Runner:
    def __init__(self):
        self.phases = []

    def forward(self, plan):
        self.phases.append(plan.phase)
        time.sleep(0.002)  # let requests overlap
        return forward_output([3] * plan.num_sequences)

    def release(self, sequence_ids):
        pass


def _serve(engine):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = HttpServer(engine, recipe=Recipe(), model="test")
    errors = []
    thread = threading.Thread(target=lambda: _run(server, port, errors), daemon=True)
    thread.start()
    base, deadline = f"http://127.0.0.1:{port}", time.monotonic() + 5
    while True:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=0.2) as response:
                assert response.status == 200
                return server, thread, errors, base
        except OSError:
            assert not errors and time.monotonic() < deadline, f"server did not become ready: {errors}"
            time.sleep(0.01)


def _run(server, port, errors):
    try:
        server.serve(port=port)
    except BaseException as error:  # noqa: BLE001 - the test reports it
        errors.append(error)


def _chat(base, text, max_tokens):
    body = json.dumps({"model": "test", "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens}).encode()
    request = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.status, json.loads(response.read())


def test_an_engine_with_decode_turns_is_served_over_http_and_closes_on_shutdown():
    runner = Runner()
    engine = EngineTurns(Engine(runner, max_running_requests=8), DecodeTurns(4, True),
                         prefill=BatchPhase.PREFILL, decode=BatchPhase.DECODE)
    server, thread, errors, base = _serve(engine)
    try:
        assert isinstance(server._coordinator, LocalHttpCoordinator)
        status, body = _chat(base, "hello", 4)
        assert status == 200 and body["choices"][0]["message"]["content"].startswith("ok")
        with ThreadPoolExecutor(6) as pool:  # replies decoding while other prompts arrive
            results = list(pool.map(lambda i: _chat(base, "x" * (8 + i), 12), range(6)))
        assert all(s == 200 for s, _ in results)
        assert BatchPhase.PREFILL in runner.phases and BatchPhase.DECODE in runner.phases
    finally:
        server.shutdown()
        thread.join(timeout=7)
    assert not thread.is_alive() and not errors
    assert engine.local.closed  # shutdown closes the engine, as for a plain one


def test_a_plain_engine_is_still_served_natively():
    server, thread, errors, base = _serve(Engine(Runner(), max_running_requests=8))
    try:
        assert server._coordinator is None
        assert _chat(base, "hi", 2)[0] == 200
    finally:
        server.shutdown()
        thread.join(timeout=7)
    assert not errors
