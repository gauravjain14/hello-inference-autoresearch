"""Keep other websites from driving the local Arc APIs through your browser.

The launcher and app API listen on 127.0.0.1 only, so nothing on the network can reach them. A web page
open in your browser still can: it may send a "simple" cross-site POST (no preflight) to
http://127.0.0.1:<port>/runs/<id>/resume and the request lands, even though CORS stops the page from
reading the answer. With DNS rebinding a page can even read local data. This middleware closes both:

- Host: every request must be addressed to this machine by a local name (127.0.0.1, localhost, [::1]).
  A rebinding page sends its own domain as Host and is refused, reads included.
- Writes (anything but GET, HEAD, OPTIONS): a browser always sends Origin on these. If it is present it
  must be a local origin; if it is absent, Sec-Fetch-Site must not say cross-site. Scripts and CLIs that
  send neither header (curl, the orchestrator, arc.* clients) are unaffected.

Extra names for tunnels or a reverse proxy: ARC_ALLOWED_HOSTS="arc.internal,..." (hostnames) and
ARC_ALLOWED_ORIGINS="https://arc.internal,..." (exact origins).
"""
from __future__ import annotations

import json
import os
import re

LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}
LOCAL_ORIGIN = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d{1,5})?$")
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def _env_set(name: str) -> set[str]:
    return {x.strip().lower().rstrip("/") for x in os.environ.get(name, "").split(",") if x.strip()}


def _hostname(host: str) -> str:
    host = host.strip().lower()
    if host.startswith("["):  # [::1]:8465
        return host.split("]", 1)[0] + "]"
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def host_allowed(host: str | None) -> bool:
    if not host:  # HTTP/1.0 or a raw client: not something a browser page can send
        return True
    name = _hostname(host)
    return name in LOCAL_HOSTS or name in _env_set("ARC_ALLOWED_HOSTS")


def origin_allowed(origin: str) -> bool:
    origin = origin.strip().lower().rstrip("/")
    return bool(LOCAL_ORIGIN.match(origin)) or origin in _env_set("ARC_ALLOWED_ORIGINS")


def refusal(method: str, headers: dict[str, str]) -> str | None:
    """Why this request must be refused, or None to let it through."""
    if not host_allowed(headers.get("host")):
        return "Arc only answers requests addressed to this machine (127.0.0.1 or localhost)."
    if method.upper() in SAFE_METHODS:
        return None
    origin = headers.get("origin")
    if origin is not None:
        if not origin_allowed(origin):
            return "Changes are only accepted from the Arc console on this machine, not from other websites."
        return None
    if headers.get("sec-fetch-site", "").lower() in {"cross-site", "same-site"}:
        return "Changes are only accepted from the Arc console on this machine, not from other websites."
    return None


class LocalOnly:
    """ASGI middleware: refuse requests from other websites (see module docstring)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        why = refusal(scope.get("method", "GET"), headers)
        if why is None:
            return await self.app(scope, receive, send)
        body = json.dumps({"detail": why}).encode()
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
