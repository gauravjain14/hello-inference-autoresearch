"""Try it (arc/try_it.py, POST /app/models/{slug}/chat): the page talks to the model's live endpoint through the app, with
the owner's key added server-side and never sent back; within the app's own limits. A mock endpoint stands in for the
launch gateway (OpenAI-compatible: GET /v1/models, a streamed POST /v1/chat/completions behind a bearer key)."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

KEY = "sk-test-owner-key-0123456789"
seen: list = []


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _auth(self) -> bool:
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "invalid key"}}')
            return False
        return True

    def do_GET(self):
        if not self._auth():
            return
        body = json.dumps({"data": [{"id": "thinkingmachines/Inkling-2-Mini"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not self._auth():
            return
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        seen.append(req)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for w in ["Hello", " there", "."]:
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': w}}]})}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 5, 'completion_tokens': 3}})}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from arc import app_api, model_results, try_it
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    keys = tmp_path / "launch_keys.json"
    keys.write_text(json.dumps({"owner": {"key": KEY, "id": "k1", "name": "owner", "created": "now", "revoked": False}}))
    monkeypatch.setattr(try_it, "key_file", lambda: keys)
    monkeypatch.setattr(model_results, "MODELS", {"x": ("m/x", "run-x")})
    monkeypatch.setattr(model_results, "_live", lambda run, model: {"live": True, "url": url})
    monkeypatch.setattr(try_it, "_recent", __import__("collections").deque())
    monkeypatch.setattr(try_it, "_active", 0)
    monkeypatch.setattr(try_it, "_models", {})
    seen.clear()
    yield TestClient(app_api.app), url
    srv.shutdown()


def test_the_page_gets_the_streamed_reply_and_never_the_key(client):
    c, _ = client
    r = c.post("/app/models/x/chat", json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 99999, "temperature": 2})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    text = r.text
    assert "Hello" in text and " there" in text and "[DONE]" in text and KEY not in text
    arc = [json.loads(ln[6:])["arc"] for ln in text.splitlines() if ln.startswith("data: {\"arc\"")]
    assert arc and arc[0]["ttft_s"] is not None and arc[0]["total_s"] >= arc[0]["ttft_s"]
    (req,) = seen
    assert req["model"] == "thinkingmachines/Inkling-2-Mini" and req["stream"] is True and req["max_tokens"] == 2048   # bounded
    assert "temperature" not in req and req["messages"] == [{"role": "user", "content": "hi"}]   # nothing else from the browser


def test_bad_requests_and_no_live_endpoint_are_refused(client, monkeypatch):
    from arc import model_results
    c, _ = client
    assert c.post("/app/models/x/chat", json={"messages": []}).status_code == 400
    assert c.post("/app/models/x/chat", json={"messages": [{"role": "tool", "content": "x"}]}).status_code == 400
    assert c.post("/app/models/nope/chat", json={"messages": [{"role": "user", "content": "x"}]}).status_code == 404
    monkeypatch.setattr(model_results, "_live", lambda run, model: {"live": False, "url": "http://x"})
    assert c.post("/app/models/x/chat", json={"messages": [{"role": "user", "content": "x"}]}).status_code == 409


def test_the_apps_own_rate_limit(client, monkeypatch):
    from arc import try_it
    c, _ = client
    monkeypatch.setattr(try_it, "RATE", 2)
    ok = [c.post("/app/models/x/chat", json={"messages": [{"role": "user", "content": "x"}]}).status_code for _ in range(3)]
    assert ok[:2] == [200, 200] and ok[2] == 429


def test_an_error_from_the_endpoint_is_said_without_the_key(client, monkeypatch):
    from arc import try_it
    c, _ = client
    monkeypatch.setattr(try_it, "owner_key", lambda: "sk-wrong-key")
    r = c.post("/app/models/x/chat", json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200 and '"error"' in r.text and "sk-wrong-key" not in r.text
