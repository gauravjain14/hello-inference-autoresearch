"""OpenAI `/v1/completions` (token-id or text prompts, prompt logprobs) in front of Resin's Rust HTTP server.

Resin serves /v1/chat/completions, /v1/responses and the Anthropic API, but has no legacy completions route and no
token-id prompts. Two pieces add them without touching the Rust frontend:

* `RawTokenRecipe` wraps the native DeepSeek-V4.1 recipe. A user message `<<ARC_TOKEN_IDS>>[ids...]` renders to
  exactly those ids (no chat template) and its parser emits plain decoded text; every other request is delegated
  to the native recipe unchanged.
* `serve_proxy` listens on the public port. POST /v1/completions is translated to such a chat request (with
  Resin's prompt_logprobs/logprobs scores) and the answer is reshaped into the OpenAI/vLLM completions format,
  including vLLM-style `prompt_logprobs` (actual token only: Resin's HTTP scores carry no prompt top-k).
  Every other path is relayed byte for byte (including SSE streams).
"""

from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RAW_PREFIX = "<<ARC_TOKEN_IDS>>"


class _RawParser:
    """Incremental detokenizer: emits TextDelta for complete UTF-8 text, flushes at finish."""

    def __init__(self, tokenizer):
        self.tokenizer, self.ids, self.sent = tokenizer, [], ""

    def _events(self, final: bool):
        from resin.recipe import TextDelta

        text = self.tokenizer.decode(self.ids, skip_special_tokens=True)  # vLLM's default for output text
        if not final and text.endswith("�"):
            return []
        delta, self.sent = text[len(self.sent):], text
        return [TextDelta(delta)] if delta else []

    def feed(self, token_ids):
        self.ids.extend(int(x) for x in token_ids)
        return self._events(False)

    def finish(self, reason):
        return self._events(True)


class RawTokenRecipe:
    """`ignore_eos=True` is the AgentX throughput mode: the harness requires `ignore_eos` on every request (InferenceX
    scenario `require_ignore_eos`), which Resin's HTTP layer does not parse, so the whole server runs without stop
    tokens and streams plain decoded text. Never use it for evals."""

    def __init__(self, native, tokenizer, *, ignore_eos=False):
        self.native, self._tokenizer, self._raw = native, tokenizer, {}
        self.ignore_eos = ignore_eos

    @property
    def stop_token_ids(self):
        return () if self.ignore_eos else self.native.stop_token_ids

    @property
    def tokenizer(self):
        return self.native.tokenizer

    @property
    def input_modalities(self):
        return getattr(self.native, "input_modalities", ["text"])

    @staticmethod
    def _raw_ids(messages):
        if len(messages) != 1:
            return None
        blocks = messages[0].content
        if len(blocks) != 1 or not hasattr(blocks[0], "text"):
            return None
        text = blocks[0].text
        if not text.startswith(RAW_PREFIX):
            return None
        return [int(x) for x in json.loads(text[len(RAW_PREFIX):])]

    def render(self, messages, *, tools=(), options=None):
        from resin.recipe import RenderedPrompt

        ids = self._raw_ids(messages)
        if ids is None:
            return self.native.render(messages, tools=tools, options=options)
        if not ids:
            raise ValueError("raw completion prompt must contain at least one token id")
        prompt = RenderedPrompt(ids)
        self._raw[id(prompt)] = prompt
        return prompt

    def create_parser(self, prompt):
        if self._raw.pop(id(prompt), None) is not None or self.ignore_eos:
            return _RawParser(self._tokenizer)
        return self.native.create_parser(prompt)


# ------------------------------------------------------------------------------------------------- HTTP proxy


def _completion_request(body: dict, tokenizer) -> tuple[dict, list[int]]:
    prompt = body.get("prompt")
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], list):
        if len(prompt) != 1:
            raise ValueError("only one prompt per request is supported")
        prompt = prompt[0]
    if isinstance(prompt, str):
        ids = tokenizer.encode(prompt, add_special_tokens=True).ids
    elif isinstance(prompt, list) and all(isinstance(x, int) for x in prompt):
        ids = list(prompt)
    else:
        raise ValueError("prompt must be a string or a list of token ids")
    if body.get("echo"):
        raise ValueError("echo is not supported")
    if (body.get("n") or 1) != 1:
        raise ValueError("only n=1 is supported")
    logprobs = body.get("logprobs")
    chat = {
        "model": body.get("model"),
        "messages": [{"role": "user", "content": RAW_PREFIX + json.dumps(ids)}],
        "max_tokens": body.get("max_tokens", 16),
        "temperature": body.get("temperature", 1.0),
        "top_p": body.get("top_p", 1.0),
        "prompt_logprobs": body.get("prompt_logprobs") is not None,
        "logprobs": logprobs is not None,
        "top_logprobs": int(logprobs or 0),
    }
    for key in ("seed", "stop", "top_k"):
        if body.get(key) is not None:
            chat[key] = body[key]
    return chat, ids


def _completion_response(chat: dict, request: dict, ids: list[int]) -> dict:
    choice = chat["choices"][0]
    scores = chat.get("resin") or {}
    out = {"index": 0, "text": choice["message"].get("content") or "", "finish_reason": choice["finish_reason"],
           "logprobs": None}
    if request.get("logprobs") is not None:
        gen = scores.get("generation_logprobs") or []
        offsets, position = [], 0
        for item in gen:
            offsets.append(position)
            position += len(item.get("token") or "")
        out["logprobs"] = {
            "tokens": [g["token"] for g in gen],
            "token_ids": [g["token_id"] for g in gen],
            "token_logprobs": [g["logprob"] for g in gen],
            "top_logprobs": [{t["token"]: t["logprob"] for t in g.get("top_logprobs", [])} for g in gen],
            "text_offset": offsets,
        }
    if request.get("prompt_logprobs") is not None:
        prompt = scores.get("prompt_logprobs") or []
        out["prompt_logprobs"] = [
            None if p is None else {str(p["token_id"]): {"logprob": p["logprob"], "rank": None,
                                                        "decoded_token": p.get("token")}}
            for p in prompt
        ]
        out["prompt_token_ids"] = ids
    return {"id": chat.get("id", "").replace("chatcmpl", "cmpl"), "object": "text_completion",
            "created": chat.get("created", int(time.time())), "model": chat.get("model"), "choices": [out],
            "usage": chat.get("usage")}


class SessionRouter:
    """Session-affine attention-DP routing: requests whose first two messages match (one agent session or subagent,
    since AgentX busts the first-turn prefix per session) stick to one DP rank so its prefix cache is reused; a new
    session goes to the rank with the fewest requests in flight."""

    def __init__(self, ranks: int, log_path: str | None = None):
        self.ranks, self.sticky, self.inflight = ranks, {}, [0] * ranks
        self.lock = threading.Lock()
        self.stats = {"sessions": 0, "requests": 0}
        self.log = open(log_path, "a", buffering=1) if log_path else None

    def acquire(self, body: dict, request_id: str | None = None) -> int:
        import hashlib
        import time

        key = hashlib.sha1(json.dumps(body.get("messages", [])[:2], sort_keys=True).encode()).hexdigest()
        with self.lock:
            rank = self.sticky.get(key)
            new = rank is None
            if new:
                rank = min(range(self.ranks), key=lambda r: (self.inflight[r], r))
                self.sticky[key] = rank
                self.stats["sessions"] += 1
            self.inflight[rank] += 1
            self.stats["requests"] += 1
            if self.log:  # one line per request: joins aiperf's x_request_id to the DP rank it was routed to
                self.log.write(json.dumps({"t": time.time(), "x_request_id": request_id, "key": key[:16],
                                           "rank": rank, "new_session": new,
                                           "inflight": list(self.inflight)}) + "\n")
            return rank

    def release(self, rank: int) -> None:
        with self.lock:
            self.inflight[rank] -= 1


def serve_proxy(port: int, upstream: int, tokenizer_path: str, *, router: SessionRouter | None = None
                ) -> ThreadingHTTPServer:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(tokenizer_path)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # quiet
            pass

        def _relay(self, method: str, body: bytes | None, rank: int | None = None):
            conn = http.client.HTTPConnection("127.0.0.1", upstream, timeout=7200)
            headers = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length")}
            if body is not None:
                headers["Content-Length"] = str(len(body))
            if rank is not None:
                headers["resin-routed-dp-rank"] = str(rank)
            conn.request(method, self.path, body=body, headers=headers)
            resp = conn.getresponse()
            self.send_response(resp.status)
            chunked = resp.getheader("Transfer-Encoding", "").lower() == "chunked" or resp.getheader(
                "Content-Length") is None
            for key, value in resp.getheaders():
                if key.lower() in ("transfer-encoding", "content-length", "connection"):
                    continue
                self.send_header(key, value)
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    data = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                    if not data:
                        break
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            else:
                data = resp.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            conn.close()

        def _json(self, status: int, payload: dict):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._relay("GET", None)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            path = self.path.split("?")[0]
            if path == "/v1/chat/completions" and router is not None:
                try:
                    rank = router.acquire(json.loads(body), self.headers.get("X-Request-Id"))
                except Exception:  # noqa: BLE001  (malformed bodies get Resin's own error)
                    return self._relay("POST", body)
                try:
                    return self._relay("POST", body, rank)
                finally:
                    router.release(rank)
            if path != "/v1/completions":
                return self._relay("POST", body)
            try:
                request = json.loads(body)
                if request.get("stream"):
                    raise ValueError("streaming /v1/completions is not supported")
                chat, ids = _completion_request(request, tokenizer)
            except Exception as error:  # noqa: BLE001
                return self._json(400, {"error": {"message": str(error), "type": "invalid_request_error"}})
            conn = http.client.HTTPConnection("127.0.0.1", upstream, timeout=7200)
            conn.request("POST", "/v1/chat/completions", body=json.dumps(chat),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            payload = json.loads(resp.read())
            conn.close()
            if resp.status != 200:
                return self._json(resp.status, payload)
            return self._json(200, _completion_response(payload, request, ids))

    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="completions-proxy", daemon=True).start()
    return server
