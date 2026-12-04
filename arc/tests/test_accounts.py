"""Accounts and roles (arc/accounts.py, docs/accounts.md): bootstrap once with the operator token, the role matrix on
every write route of both apps, the member on every record a write makes, sessions with their CSRF header, removal
stopping tokens and sessions at once, viewers without spend, no secret in a ledger or a GET, and steering signed as the
member who asked.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_accounts.py
"""
from __future__ import annotations

import json
import os
import re
import stat

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from arc import accounts, app_api, launcher, ledger, review, runs, signing, steering

from arc.tests.test_steering import RID, FakeOrch, plan_proposal


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    monkeypatch.setattr(runs, "RUNS", tmp_path / "runs")
    (tmp_path / "runs" / RID).mkdir(parents=True)
    (tmp_path / "runs" / RID / "spec.json").write_text(json.dumps({"model": "openai/gpt-oss-20b", "dry_run": True}))
    signing.key(create=True)
    return tmp_path, review.operator_secret(create=True).decode()


def boot(home, client=None):
    _, op = home
    c = client or TestClient(app_api.app)
    r = c.post("/app/org/bootstrap", json={"email": "owner@example.com", "name": "owner"},
               headers={"X-Arc-Operator-Token": op})
    assert r.status_code == 200, r.text
    return r.json()


def bearer(t: str) -> dict:
    return {"Authorization": f"Bearer {t}"}


def people(home):
    """An admin, an engineer and a viewer, each with a token."""
    b = boot(home)
    c = TestClient(app_api.app)
    adm = b["admin"]["token"]
    out = {"admin": adm}
    for role in ("engineer", "viewer"):
        r = c.post("/app/org/members", json={"email": f"{role}@example.com", "name": f"an {role}", "role": role},
                   headers=bearer(adm))
        assert r.status_code == 200, r.text
        out[role] = r.json()["token"]
    return out, b


def _fill(tmpl: str) -> str:
    return re.sub(r"\{[^}]+\}", "x", tmpl)


# ---- before accounts: nothing changes ------------------------------------------------------------------------------
def test_before_bootstrap_the_operator_token_works_as_before_and_records_a_legacy_actor(home):
    _, op = home
    c = TestClient(app_api.app)
    assert c.get("/app/me").json() == {"signed_in": False, "accounts": False}
    assert c.post("/app/alerts", json={"by": "owner", "alert": "error_rate", "target": 0.2}).status_code == 403
    r = c.post("/app/alerts", json={"by": "owner", "alert": "error_rate", "target": 0.2},
               headers={"X-Arc-Operator-Token": op})
    assert r.status_code == 200, r.text
    recs = [x for x in ledger.read("app-alerts", "rules")]
    assert recs and recs[-1]["actor"] == {"legacy": "owner"}


# ---- bootstrap -----------------------------------------------------------------------------------------------------
def test_bootstrap_needs_the_operator_token_and_runs_once(home):
    c = TestClient(app_api.app)
    assert c.post("/app/org/bootstrap", json={"email": "o@example.com"}, headers={"X-Arc-Operator-Token": "no"}
                  ).status_code == 403
    b = boot(home)
    assert b["admin"]["member"]["role"] == "admin" and b["admin"]["token"].startswith("arc_pat_")
    assert [e["member"]["name"] for e in b["engineers"]] == ["lead"]  # the other legacy owner, as an engineer
    assert accounts.enabled() and accounts.org()["name"] == "default"
    r = c.post("/app/org/bootstrap", json={"email": "x@example.com"}, headers={"X-Arc-Operator-Token": home[1]})
    assert r.status_code == 409
    # the operator token now authorises nothing else
    r = c.post("/app/alerts", json={"by": "owner", "alert": "error_rate", "target": 0.2},
               headers={"X-Arc-Operator-Token": home[1]})
    assert r.status_code == 401


# ---- the role matrix -------------------------------------------------------------------------------------------------
def test_every_write_route_of_both_apps_has_a_role():
    for app in (app_api.app, launcher.app):
        for route in app.routes:
            for m in getattr(route, "methods", None) or ():
                if m in ("GET", "HEAD"):
                    continue
                path = route.path.replace("{path:path}", "{path}")
                assert (m, path) in accounts.ROUTE_ROLES or (m, path) in accounts.OPEN, (m, path)


def test_the_role_matrix_on_every_write_route(home):
    who, _ = people(home)
    clients = {"app": TestClient(app_api.app), "launcher": TestClient(launcher.app)}
    for (m, tmpl), need in accounts.ROUTE_ROLES.items():
        c = clients["app" if tmpl.startswith("/app/") else "launcher"]
        path = _fill(tmpl)
        for role, tok in who.items():
            r = c.request(m, path, json={}, headers=bearer(tok))
            denied = r.status_code in (401, 403) and "needs a" in r.text
            allowed = accounts.RANK[role] >= accounts.RANK[need]
            assert denied != allowed, (m, tmpl, role, r.status_code, r.text[:200])
        r = c.request(m, path, json={})  # nobody signed in
        assert r.status_code == 401, (m, tmpl)
    # a GET needs a member too
    assert clients["app"].get("/app/capacity").status_code == 401
    assert clients["app"].get("/app/health").status_code == 200


# ---- the actor on every record -------------------------------------------------------------------------------------
def test_a_write_records_the_member_who_made_it_and_the_audit_lists_it(home):
    who, _ = people(home)
    c = TestClient(app_api.app)
    r = c.post("/app/alerts", json={"alert": "error_rate", "target": 0.2, "by": "someone else"},
               headers=bearer(who["engineer"]))
    assert r.status_code == 200, r.text
    rec = ledger.read("app-alerts", "rules")[-1]
    assert rec["actor"]["name"] == "an engineer" and rec["actor"]["role"] == "engineer" and rec["actor"]["via"] == "api"
    assert rec["actor"]["token_id"].startswith("t-") and rec["by"] == "an engineer"  # the member, not the body's `by`
    a = c.get("/app/audit", headers=bearer(who["viewer"])).json()["records"]
    assert any(x["run"] == "app-alerts" and x["actor"]["name"] == "an engineer" for x in a)


# ---- sessions --------------------------------------------------------------------------------------------------------
def test_a_session_signs_in_and_its_writes_need_the_csrf_header(home):
    who, _ = people(home)
    c = TestClient(app_api.app)
    r = c.post("/app/session", json={"token": who["engineer"]})
    assert r.status_code == 200 and "httponly" in r.headers["set-cookie"].lower()
    assert "samesite=strict" in r.headers["set-cookie"].lower()
    csrf = r.json()["csrf"]
    assert c.get("/app/me").json()["member"]["name"] == "an engineer"
    body = {"alert": "error_rate", "target": 0.2}
    assert c.post("/app/alerts", json=body).status_code == 403
    r = c.post("/app/alerts", json=body, headers={"X-Arc-CSRF": csrf})
    assert r.status_code == 200, r.text
    assert ledger.read("app-alerts", "rules")[-1]["actor"]["via"] == "app"
    c.post("/app/session/end", headers={"X-Arc-CSRF": csrf})
    assert c.get("/app/me").json()["signed_in"] is False


def test_a_removed_members_token_and_session_stop_at_once(home):
    who, _ = people(home)
    c, s = TestClient(app_api.app), TestClient(app_api.app)
    s.post("/app/session", json={"token": who["engineer"]})
    mid = c.get("/app/me", headers=bearer(who["engineer"])).json()["member"]["id"]
    assert s.get("/app/capacity").status_code == 200
    r = c.post(f"/app/org/members/{mid}", json={"remove": True}, headers=bearer(who["admin"]))
    assert r.status_code == 200 and r.json()["status"] == "removed"
    assert c.get("/app/capacity", headers=bearer(who["engineer"])).status_code == 401
    assert s.get("/app/capacity").status_code == 401
    assert "an engineer" not in review.owners()


def test_the_last_admin_stays_and_a_revoked_token_stops(home):
    who, _ = people(home)
    c = TestClient(app_api.app)
    me = c.get("/app/me", headers=bearer(who["admin"])).json()
    assert c.post(f"/app/org/members/{me['member']['id']}", json={"role": "viewer"},
                  headers=bearer(who["admin"])).status_code == 409
    new = c.post("/app/me/tokens", headers=bearer(who["viewer"])).json()
    assert c.get("/app/capacity", headers=bearer(new["token"])).status_code == 200
    assert c.post(f"/app/me/tokens/{new['token_id']}/revoke", headers=bearer(who["viewer"])).status_code == 200
    assert c.get("/app/capacity", headers=bearer(new["token"])).status_code == 401


# ---- viewers and spend -----------------------------------------------------------------------------------------------
def test_a_viewer_gets_no_spend_in_json_or_event_streams(home):
    who, _ = people(home)
    app = FastAPI()
    app.add_middleware(accounts.Guard)

    @app.get("/x")
    def x() -> dict:
        return {"usd": 1.0, "rows": [{"cost_per_1m": 2.0, "ttft_s": 0.3, "spend": {"total": 9}}], "name": "a"}

    @app.get("/s")
    def s():
        return StreamingResponse(iter(['data: {"usd": 1, "n": 2}\n\n', 'data: {"bill_usd": 3}\n\n']),
                                 media_type="text/event-stream")
    c = TestClient(app)
    assert c.get("/x", headers=bearer(who["viewer"])).json() == {"rows": [{"ttft_s": 0.3}], "name": "a"}
    assert c.get("/x", headers=bearer(who["engineer"])).json()["usd"] == 1.0
    text = c.get("/s", headers=bearer(who["viewer"])).text
    assert '"n": 2' in text and "usd" not in text
    api = TestClient(app_api.app)
    assert api.get("/app/me", headers=bearer(who["viewer"])).json()["redacted"]
    assert api.get("/app/me", headers=bearer(who["engineer"])).json()["redacted"] is None


# ---- secrets -------------------------------------------------------------------------------------------------------
def test_no_secret_in_a_ledger_or_a_get_and_the_secrets_file_is_private(home):
    who, b = people(home)
    root, op = home
    texts = [p.read_text() for p in (root / "runs").glob("*/ledger/*.jsonl")]
    c = TestClient(app_api.app)
    texts += [c.get(p, headers=bearer(who["admin"])).text for p in ("/app/me", "/app/org", "/app/org/members",
                                                                     "/app/audit")]
    for t in texts:
        for secret in [*who.values(), op]:
            assert secret not in t
    st = os.stat(root / "state" / "members.json")
    assert stat.S_IMODE(st.st_mode) == 0o600


# ---- steering, signed as the member ----------------------------------------------------------------------------------
def test_steering_is_signed_as_the_member_and_the_orchestrator_applies_it(home):
    who, _ = people(home)
    o = FakeOrch()
    p = plan_proposal(o)
    c = TestClient(launcher.app)
    # the operator token alone no longer steers
    r = c.post(f"/v1/runs/{RID}/pause", json={"by": "owner"}, headers={"X-Arc-Operator-Token": home[1]})
    assert r.status_code == 401
    r = c.post(f"/v1/runs/{RID}/nudge", json={"by": "owner", "text": "look at the router"},
               headers=bearer(who["engineer"]))
    assert r.status_code == 200, r.text
    req = [x for x in ledger.read(RID, "control") if x["kind"] == "steer_requested"][-1]
    assert req["by"] == "an engineer" and req["actor"]["name"] == "an engineer"
    o.steer.apply_pending()
    out = [x for x in ledger.read(RID, steering.OUT) if x["kind"] in ("steer_applied", "steer_refused")]
    assert out and out[-1]["kind"] == "steer_applied", out
    # a request whose signed actor names someone other than its `by` is refused
    secret = review.operator_secret()
    body = {**{k: req.get(k) for k in steering.SIGNED_FIELDS}, "by": "owner", "nonce": "forged-1",
            "actor": req["actor"]}
    ledger.append(RID, "control", {"kind": "steer_requested", **body, "mac": review._mac(secret, body)})
    o.steer.apply_pending()
    last = [x for x in ledger.read(RID, steering.OUT) if x["kind"] in ("steer_applied", "steer_refused")][-1]
    assert last["kind"] == "steer_refused" and "another's name" in json.dumps(last)
    assert p["id"]
