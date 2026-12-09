"""Other websites can't drive the local Arc APIs through the operator's browser (arc/local_guard.py).

Before this guard, a page on any site could send a simple cross-site POST (text/plain, no preflight) to
http://127.0.0.1:<launcher>/runs/<id>/resume or /stop and the launcher acted on it (CORS only hides the answer),
and a DNS-rebinding page could read local data. Scripts and CLIs, which send no Origin, keep working."""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from arc import app_api, launcher, local_guard
from arc.local_guard import refusal

EVIL = "https://evil.example"
LOCAL = "http://127.0.0.1:8460"


@pytest.mark.parametrize("method,headers,refused", [
    ("POST", {"host": "127.0.0.1:8465"}, False),                                   # curl / orchestrator / CLI
    ("POST", {"host": "127.0.0.1:8465", "origin": LOCAL}, False),                  # the console via its proxy
    ("POST", {"host": "localhost:8465", "origin": "http://localhost:8460"}, False),
    ("POST", {"host": "[::1]:8465", "origin": "http://[::1]:8460"}, False),
    ("POST", {"host": "127.0.0.1:8465", "origin": EVIL}, True),                    # cross-site simple POST
    ("POST", {"host": "127.0.0.1:8465", "origin": "null"}, True),                  # sandboxed iframe, file://, data:
    ("POST", {"host": "127.0.0.1:8465", "origin": "http://127.0.0.1.evil.example"}, True),
    ("POST", {"host": "127.0.0.1:8465", "sec-fetch-site": "cross-site"}, True),    # a browser that omitted Origin
    ("GET", {"host": "127.0.0.1:8465", "origin": EVIL}, False),                    # reads: CORS hides the answer
    ("GET", {"host": "evil.example:8465"}, True),                                  # DNS rebinding, reads included
    ("POST", {"host": "evil.example:8465", "origin": "http://evil.example:8465"}, True),
    ("GET", {}, False),                                                             # no Host: not a browser page
])
def test_refusal_table(method, headers, refused):
    assert (refusal(method, headers) is not None) == refused


def test_extra_names_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("ARC_ALLOWED_HOSTS", "arc.internal")
    monkeypatch.setenv("ARC_ALLOWED_ORIGINS", "https://arc.internal")
    assert refusal("POST", {"host": "arc.internal", "origin": "https://arc.internal"}) is None
    assert refusal("POST", {"host": "arc.internal", "origin": EVIL}) is not None


def _app():
    app = FastAPI()
    app.add_middleware(CORSMiddleware, allow_origin_regex=r"https?://(127\.0\.0\.1|localhost)(:\d+)?",
                       allow_methods=["GET", "POST"], allow_headers=["*"])
    app.add_middleware(local_guard.LocalOnly)
    calls = []

    @app.post("/runs/{rid}/resume")
    def resume(rid: str):
        calls.append(rid)
        return {"ok": True}

    @app.get("/runs")
    def runs():
        return {"runs": []}

    return app, calls


def test_a_cross_site_post_never_reaches_the_handler():
    app, calls = _app()
    c = TestClient(app, base_url="http://127.0.0.1:8465")
    r = c.post("/runs/r1/resume", content="{}", headers={"origin": EVIL, "content-type": "text/plain"})
    assert r.status_code == 403 and "other websites" in r.json()["detail"] and calls == []
    assert c.post("/runs/r1/resume", headers={"origin": LOCAL}).status_code == 200
    assert c.post("/runs/r1/resume").status_code == 200  # a script with no Origin
    assert calls == ["r1", "r1"]


def test_dns_rebinding_cannot_read_and_cors_preflight_still_works():
    app, _ = _app()
    assert TestClient(app, base_url="http://evil.example:8465").get("/runs").status_code == 403
    c = TestClient(app, base_url="http://127.0.0.1:8465")
    assert c.get("/runs").status_code == 200
    pre = c.options("/runs/r1/resume", headers={"origin": LOCAL, "access-control-request-method": "POST"})
    assert pre.status_code == 200 and pre.headers["access-control-allow-origin"] == LOCAL


@pytest.mark.parametrize("app", [launcher.app, app_api.app], ids=["launcher", "app_api"])
def test_both_local_apis_install_the_guard(app):
    assert any(m.cls is local_guard.LocalOnly for m in app.user_middleware)


def test_the_launcher_refuses_a_cross_site_resume_and_accepts_the_console():
    c = TestClient(launcher.app, base_url="http://127.0.0.1:8465")
    rid = "no-such-run-for-local-guard-test"
    evil = c.post(f"/runs/{rid}/resume", content="", headers={"origin": EVIL, "content-type": "text/plain"})
    assert evil.status_code == 403
    assert c.post(f"/runs/{rid}/resume", headers={"origin": LOCAL}).status_code == 404  # reached the handler
