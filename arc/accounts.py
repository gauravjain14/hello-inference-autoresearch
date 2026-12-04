"""Accounts and roles (docs/accounts.md), built with the reversible defaults the lead chose on 2026-12-04: one
organisation, local personal tokens and session cookies (no OIDC yet), viewers do not see spend, no invitation mail.

  roles      viewer < engineer < admin. Every write route's minimum role is in ROUTE_ROLES (the OpenAPI document states
             it as x-arc-role); a GET needs a viewer; a write that is not listed needs an admin (deny by default)
  sign-in    a personal token (Authorization: Bearer arc_pat_...), or a session cookie (POST /app/session with the
             token: HttpOnly, SameSite=Strict, 12 h) whose writes also send the session's CSRF header (X-Arc-CSRF)
  actor      Guard sets the member behind a request for its duration (ledger.ACTOR), and every ledger record written
             meanwhile carries it; a signed request (steering, review acceptance) signs over it
  viewers    every JSON key naming spend, cost, usd, a bill, a price or a budget is left out of what a viewer receives
  storage    the hash-chained run `app-org` in the canonical home (streams org, members, tokens, sessions: no secret;
             a token is its id and a sha256 prefix); the secrets (token and session hashes) in the canonical
             state/members.json, mode 600
  bootstrap  until an admin exists everything works as before: the operator token and an owner's name, recorded as
             actor {legacy: name}. POST /app/org/bootstrap with the operator token creates the first admin, once, and
             turns the other legacy owners into engineers (their tokens shown once). From then on the operator token
             authorises nothing but that route.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path

from arc import canonical, ledger

RUN = "app-org"
ROLES = ("viewer", "engineer", "admin")
RANK = {r: i for i, r in enumerate(ROLES)}
SESSION_S = 12 * 3600
COOKIE = "arc_session"
CSRF_HEADER = "x-arc-csrf"
# the minimum role of every write route (method, path template) of the launcher (/v1 and its older root routes) and
# the app API (/app); arc/tests/test_accounts.py fails when a write route of either app is in neither this nor OPEN
ROUTE_ROLES = {
    # the app API
    ("POST", "/app/alerts"): "engineer", ("POST", "/app/alerts/evaluate"): "engineer",
    ("POST", "/app/notifications"): "admin", ("POST", "/app/notifications/{sid}"): "admin",
    ("POST", "/app/runs/{rid}/steer/{path}"): "engineer", ("POST", "/app/models/{slug}/chat"): "engineer",
    ("POST", "/app/session/end"): "viewer",
    ("POST", "/app/me/tokens"): "viewer", ("POST", "/app/me/tokens/{tid}/revoke"): "viewer",
    ("POST", "/app/org"): "admin", ("POST", "/app/org/members"): "admin", ("POST", "/app/org/members/{mid}"): "admin",
    # a model's deployments (arc/deployments.py): the price and keys are the business's (admin); serving a version is
    # an engineer's call within the launch rule
    ("POST", "/app/models/{slug}/deployments/price"): "admin", ("POST", "/app/models/{slug}/deployments/keys"): "admin",
    ("POST", "/app/models/{slug}/deployments/keys/{key_id}/revoke"): "admin",
    ("POST", "/app/models/{slug}/deployments/keys/{key_id}/limits"): "admin",
    ("POST", "/app/models/{slug}/deployments/swap"): "engineer", ("POST", "/app/models/{slug}/deployments/rollback"): "engineer",
    ("POST", "/app/models/{slug}/slo"): "admin",  # the launch endpoint's SLO targets (arc/endpoint_ops.py)
    # the launcher: computations that change nothing
    ("POST", "/feasibility"): "viewer", ("POST", "/v1/plan"): "viewer", ("POST", "/v1/preview"): "viewer",
    # the launcher: runs, releases, steering and review acceptance
    ("POST", "/runs"): "engineer", ("POST", "/v1/runs"): "engineer",
    ("POST", "/runs/{rid}/stop"): "engineer", ("POST", "/v1/runs/{rid}/stop"): "engineer",
    ("POST", "/runs/{rid}/resume"): "engineer", ("POST", "/v1/runs/{rid}/resume"): "engineer",
    ("POST", "/runs/{rid}/reload"): "engineer", ("POST", "/v1/runs/{rid}/reload"): "engineer",
    ("POST", "/runs/{rid}/jobs"): "engineer", ("POST", "/v1/runs/{rid}/jobs"): "engineer",
    ("POST", "/runs/{rid}/jobs/{tag}/cancel"): "engineer", ("POST", "/v1/runs/{rid}/jobs/{tag}/cancel"): "engineer",
    ("POST", "/runs/{rid}/priority"): "engineer", ("POST", "/v1/runs/{rid}/priority"): "engineer",
    ("POST", "/runs/{rid}/hold"): "engineer", ("POST", "/runs/{rid}/release"): "engineer",
    ("POST", "/runs/{rid}/timeline"): "engineer",
    ("POST", "/v1/runs/{rid}/nudge"): "engineer", ("POST", "/v1/runs/{rid}/redirect"): "engineer",
    ("POST", "/v1/runs/{rid}/pause"): "engineer", ("POST", "/v1/runs/{rid}/review-window"): "engineer",
    ("POST", "/v1/runs/{rid}/proposals/{pid}/edit"): "engineer",
    ("POST", "/v1/runs/{rid}/proposals/{pid}/approve"): "engineer",
    ("POST", "/v1/runs/{rid}/proposals/{pid}/veto"): "engineer",
    ("POST", "/v1/runs/{rid}/reviews/{request}/accept"): "engineer",
}
# answered without a member: health, signing in, bootstrap (it checks the operator token itself), and who-am-I
OPEN = {("GET", "/app/health"), ("GET", "/v1/health"), ("POST", "/app/session"), ("POST", "/app/org/bootstrap"),
        ("GET", "/app/me")}
SPEND = re.compile(r"(spend|cost|usd|bill|price|budget|dollar)", re.I)  # what a viewer does not see


class Denied(PermissionError):
    def __init__(self, status: int, why: str):
        super().__init__(why)
        self.status = status


# ---- storage: the canonical home -----------------------------------------------------------------------------------
def _root() -> Path:
    return canonical.home(ledger.ROOT)


def _secrets_path() -> Path:
    return canonical.state("members.json", ledger.ROOT)


def _secrets() -> dict:
    try:
        return json.loads(_secrets_path().read_text())
    except (OSError, ValueError):
        return {"tokens": {}, "sessions": {}}


def _save(d: dict) -> None:
    p = _secrets_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps(d))
    os.replace(tmp, p)


def _sha(x: str) -> str:
    return hashlib.sha256(str(x).encode()).hexdigest()


def _append(stream: str, rec: dict) -> str:
    return ledger.append(RUN, stream, rec, root=_root())


_read_cache: dict = {}


def _read(stream: str) -> list[dict]:
    """The org ledger's records (read here, not through ledger.read, which tests replace; cached by the file's stat:
    every request reads the members)."""
    p = _root() / "runs" / RUN / "ledger" / f"{stream}.jsonl"
    try:
        st = p.stat()
    except OSError:
        return []
    key = (st.st_size, st.st_mtime_ns)
    if _read_cache.get(str(p), (None,))[0] != key:
        rows = [json.loads(ln)["rec"] for ln in p.read_text().splitlines() if ln.strip()]
        _read_cache[str(p)] = (key, rows)
    return _read_cache[str(p)][1]


def members() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in _read("members"):
        if r.get("id"):
            out[r["id"]] = {**out.get(r["id"], {}),
                            **{k: v for k, v in r.items() if k not in ("kind", "actor", "summary") and v is not None}}
    return out


def org() -> dict | None:
    rows = [r for r in _read("org") if r.get("kind") == "org"]
    return {k: v for k, v in rows[-1].items() if k not in ("kind", "actor", "summary")} if rows else None


def enabled() -> bool:
    """Accounts are on once an active admin exists."""
    return any(m.get("role") == "admin" and m.get("status") == "active" for m in members().values())


def engineer_names() -> list[str]:
    """Active members who may steer (engineer or admin), by name: owners for steering's and review's checks."""
    return [m["name"] for m in members().values()
            if m.get("status") == "active" and RANK.get(m.get("role"), -1) >= RANK["engineer"]]


def _new_token(member_id: str) -> tuple[str, str]:
    token = "arc_pat_" + secrets.token_urlsafe(32)
    tid = "t-" + secrets.token_hex(6)
    d = _secrets()
    d.setdefault("tokens", {})[_sha(token)] = {"member": member_id, "id": tid, "created": time.time(), "revoked": False}
    _save(d)
    _append("tokens", {"kind": "token_created", "id": tid, "member": member_id, "sha256_prefix": _sha(token)[:12]})
    return token, tid


def _unique(name: str) -> str:
    name = str(name or "").strip()
    if not re.fullmatch(r"[\w .'-]{1,60}", name):
        raise Denied(422, "name: 1-60 letters, digits, spaces, . ' - or _")
    if name in {m.get("name") for m in members().values() if m.get("status") != "removed"}:
        raise Denied(409, f"the name {name!r} is taken (names are how records say who did what)")
    return name


def _add(email: str, name: str, role: str, created_by: str) -> dict:
    if role not in ROLES:
        raise Denied(422, f"role must be one of {', '.join(ROLES)}")
    if email and not re.fullmatch(r"[^@\s]+@[^@\s]+", str(email)):
        raise Denied(422, "email: an address")
    name = _unique(name)
    mid = f"m-{secrets.token_hex(4)}"
    _append("members", {"kind": "member", "id": mid, "email": email or None, "name": name, "role": role,
                        "status": "active", "created_by": created_by,
                        "summary": f"{name} added as {role} by {created_by}"})
    token, tid = _new_token(mid)
    return {"member": public(members()[mid]), "token": token, "token_id": tid}


def public(m: dict) -> dict:
    return {k: m.get(k) for k in ("id", "name", "email", "role", "status", "created_by", "t")}


# ---- bootstrap, members, tokens --------------------------------------------------------------------------------------
def bootstrap(operator_token: str, email: str, name: str = "owner", org_name: str = "default") -> dict:
    """The first admin, once: the operator token proves shell access. The other legacy owner names (state/operator.json
    `owners`) become engineers (docs/accounts.md, Migration). Every token is shown once, here."""
    from arc import review
    secret = review.operator_secret()
    if not secret or not hmac.compare_digest(str(operator_token or "").encode(), secret):
        raise Denied(403, "bootstrap needs the operator token (python -m arc.review operator-secret)")
    if enabled():
        raise Denied(409, "an admin exists: bootstrap ran already (an admin adds members)")
    if not org():
        _append("org", {"kind": "org", "id": "org-1", "name": str(org_name or "default")[:80],
                        "summary": "the organisation"})
    out = {"admin": _add(email, name, "admin", "bootstrap"), "engineers": []}
    for legacy in review.legacy_owners():
        if legacy not in {m.get("name") for m in members().values()}:
            out["engineers"].append(_add("", legacy, "engineer", "bootstrap (a legacy owner)"))
    out["note"] = "each token is shown once: hand each over; the operator token now opens only this route"
    return out


def set_org(name: str, by: str) -> dict:
    _append("org", {"kind": "org", "id": "org-1", "name": str(name or "").strip()[:80] or "default",
                    "summary": f"organisation named by {by}"})
    return org()


def add_member(email: str, name: str, role: str, by: str) -> dict:
    """An admin adds a member, active at once (no invitation mail): the member's first token, shown once to the admin
    to hand over."""
    if not re.fullmatch(r"[^@\s]+@[^@\s]+", str(email or "")):
        raise Denied(422, "email: an address")
    return {**_add(email, name, role, by), "note": "hand the token over; it is shown once (no mail is sent)"}


def change_member(mid: str, by: str, role: str | None = None, remove: bool = False) -> dict:
    ms = members()
    if mid not in ms or ms[mid].get("status") == "removed":
        raise Denied(404, f"no member {mid!r}")
    if role is not None and role not in ROLES:
        raise Denied(422, f"role must be one of {', '.join(ROLES)}")
    admins = [m for m in ms.values() if m.get("role") == "admin" and m.get("status") == "active"]
    if ms[mid].get("role") == "admin" and len(admins) == 1 and (remove or (role and role != "admin")):
        raise Denied(409, "the last admin can't be removed or demoted")
    if remove:
        d = _secrets()
        for v in d.get("tokens", {}).values():
            if v["member"] == mid:
                v["revoked"] = True
        d["sessions"] = {k: v for k, v in d.get("sessions", {}).items() if v["member"] != mid}
        _save(d)
        _append("members", {"kind": "member", "id": mid, "status": "removed",
                            "summary": f"{ms[mid]['name']} removed by {by}: tokens and sessions stopped"})
    elif role:
        _append("members", {"kind": "member", "id": mid, "role": role,
                            "summary": f"{ms[mid]['name']} set to {role} by {by}"})
    return public(members()[mid])


def create_token(mid: str) -> dict:
    token, tid = _new_token(mid)
    return {"token": token, "token_id": tid, "note": "shown once"}


def revoke_token(mid: str, tid: str) -> dict:
    d = _secrets()
    hit = [v for v in d.get("tokens", {}).values() if v["id"] == tid and v["member"] == mid]
    if not hit:
        raise Denied(404, f"no token {tid!r} of yours")
    for v in hit:
        v["revoked"] = True
    _save(d)
    _append("tokens", {"kind": "token_revoked", "id": tid, "member": mid})
    return {"revoked": tid}


def tokens_of(mid: str) -> list[dict]:
    return [{"id": v["id"], "created": v["created"], "revoked": v["revoked"]}
            for v in _secrets().get("tokens", {}).values() if v["member"] == mid]


# ---- sign-in and the request's member ------------------------------------------------------------------------------
def by_token(token: str) -> dict | None:
    v = _secrets().get("tokens", {}).get(_sha(token or ""))
    if not token or not v or v.get("revoked"):
        return None
    m = members().get(v["member"])
    return {**m, "token_id": v["id"]} if m and m.get("status") == "active" else None


def sign_in(token: str) -> dict:
    m = by_token(token)
    if not m:
        raise Denied(401, "no active member has this token")
    sid, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(16)
    d = _secrets()
    now = time.time()
    d["sessions"] = {k: v for k, v in d.get("sessions", {}).items() if v["expires"] > now}
    d["sessions"][_sha(sid)] = {"member": m["id"], "csrf": csrf, "expires": now + SESSION_S}
    _save(d)
    _append("sessions", {"kind": "signed_in", "member": m["id"], "name": m["name"], "token_id": m["token_id"]})
    return {"session": sid, "csrf": csrf, "member": public(m), "expires_s": SESSION_S}


def sign_out(sid: str) -> None:
    d = _secrets()
    if d.get("sessions", {}).pop(_sha(sid or ""), None):
        _save(d)


def resolve(authorization: str | None, cookie: str | None, csrf: str | None, write: bool) -> dict | None:
    """The member behind a request: a bearer token, else a session cookie (a write also needs its CSRF header)."""
    if authorization and authorization.lower().startswith("bearer "):
        m = by_token(authorization.split(None, 1)[1].strip())
        return {**m, "via": "api"} if m else None
    if cookie:
        s = _secrets().get("sessions", {}).get(_sha(cookie))
        if not s or s["expires"] < time.time():
            return None
        if write and not (csrf and hmac.compare_digest(str(csrf), s["csrf"])):
            raise Denied(403, "a write from a session needs its CSRF header (X-Arc-CSRF)")
        m = members().get(s["member"])
        return {**m, "via": "app", "token_id": None} if m and m.get("status") == "active" else None
    return None


def _matches(tmpl: str, path: str) -> bool:
    a, b = tmpl.strip("/").split("/"), path.strip("/").split("/")
    if a and a[-1] == "{path}" and len(b) >= len(a):  # a path parameter takes the rest
        b = b[:len(a) - 1] + ["/".join(b[len(a) - 1:])]
    return len(a) == len(b) and all(x == y or (x.startswith("{") and x.endswith("}") and y) for x, y in zip(a, b))


def role_of(method: str, path: str) -> str:
    """The minimum role of a request: its route's, a GET's viewer, an unlisted write's admin (deny by default)."""
    for (m, tmpl), role in ROUTE_ROLES.items():
        if m == method and _matches(tmpl, path):
            return role
    return "viewer" if method in ("GET", "HEAD", "OPTIONS") else "admin"


def actor_of(m: dict) -> dict:
    return {"member": m["id"], "name": m["name"], "role": m["role"], "via": m.get("via"), "token_id": m.get("token_id")}


def check(method: str, path: str, authorization: str | None, cookie: str | None, csrf: str | None) -> dict | None:
    """The actor of a request when accounts are on (Denied when it may not); None when they are off (legacy rules) or
    for an open route without credentials."""
    if method == "OPTIONS" or not enabled():  # a CORS preflight carries no credentials; the CORS middleware answers it
        return None
    write = method not in ("GET", "HEAD")
    if (method, path) in OPEN:
        try:
            m = resolve(authorization, cookie, csrf, False)
        except Denied:
            m = None
        return actor_of(m) if m else None
    m = resolve(authorization, cookie, csrf, write)
    if not m:
        raise Denied(401, "sign in: a personal token (Authorization: Bearer arc_pat_...) or a session (POST /app/session)")
    need = role_of(method, path)
    if RANK[m["role"]] < RANK[need]:
        raise Denied(403, f"{m['name']} is a {m['role']}; {method} {path} needs a {need}")
    return actor_of(m)


def authorise(token: str, by: str, what: str) -> str:
    """A write's check, shared by steering, review acceptance and the app's own writes. Accounts on: the request's
    member (Guard checked the role; the operator token counts for nothing), and their name is the `by`. Off: as
    before, the operator token and an owner's name, and the write records actor {legacy: by}."""
    from arc import review
    actor = ledger.ACTOR.get()
    if actor and actor.get("member"):
        return actor["name"]
    if enabled():
        raise PermissionError(f"{what} needs a signed-in member (engineer or admin)")
    secret = review.operator_secret()
    if not secret or not hmac.compare_digest(str(token or "").encode(), secret):
        raise PermissionError(f"{what} needs the operator token (python -m arc.review operator-secret)")
    if by not in review.owners():
        raise PermissionError(f"{by!r} is not on the owners list (state/operator.json `owners`)")
    ledger.ACTOR.set({"legacy": by})
    return by


def signed_actor(rec: dict) -> dict:
    """The part of a signed request's body its signature covers for the actor: a member actor only (a legacy actor is
    said on the record but not signed, so records signed before accounts verify as they did)."""
    a = rec.get("actor")
    return {"actor": a} if isinstance(a, dict) and a.get("member") else {}


def hide_spend(x, role: str | None):
    """A viewer's copy of a response: every key that names spend, a cost, usd, a bill, a price or a budget left out."""
    if role != "viewer":
        return x
    if isinstance(x, dict):
        return {k: hide_spend(v, role) for k, v in x.items() if not SPEND.search(str(k))}
    if isinstance(x, list):
        return [hide_spend(v, role) for v in x]
    return x


def audit(since: str | None = None, member: str | None = None, run: str | None = None, limit: int = 500) -> list:
    """Every ledger record with a member actor, across the runs of this home and the canonical one (newest first), each
    with its ledger line."""
    out, seen = [], set()
    for base in {Path(ledger.ROOT), Path(_root())}:
        for f in sorted((base / "runs").glob("*/ledger/*.jsonl")):
            rid = f.parent.parent.name
            if (run and rid != run) or f.resolve() in seen:
                continue
            seen.add(f.resolve())
            for i, ln in enumerate(f.read_text(errors="replace").splitlines()):
                if '"member"' not in ln:
                    continue
                try:
                    row = json.loads(ln)
                except ValueError:
                    continue
                rec = row.get("rec") or {}
                act = rec.get("actor") if isinstance(rec.get("actor"), dict) else {}
                if not act.get("member") or (member and act["member"] != member):
                    continue
                if since and str(rec.get("t") or "") < since:
                    continue
                out.append({"run": rid, "stream": f.stem, "line": i + 1, "sha": row.get("sha"), "t": rec.get("t"),
                            "kind": rec.get("kind"), "actor": act, "summary": rec.get("summary")})
    out.sort(key=lambda r: str(r.get("t")), reverse=True)
    return out[:limit]


# ---- the request guard (an ASGI middleware on the launcher and the app API) ------------------------------------------
class Guard:
    """Checks every request against the member and the route's role (when accounts are on), sets the actor for the
    request's duration, and gives a viewer every JSON (and event-stream) response without spend."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
        cookie = _cookie(headers.get("cookie", ""), COOKIE)
        try:
            actor = check(scope["method"], scope["path"], headers.get("authorization"), cookie, headers.get(CSRF_HEADER))
        except Denied as e:
            body = json.dumps({"detail": str(e)}).encode()
            await send({"type": "http.response.start", "status": e.status,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"content-length", str(len(body)).encode())]})
            await send({"type": "http.response.body", "body": body})
            return
        tok = ledger.ACTOR.set(actor)
        try:
            await self.app(scope, receive, _viewer_send(send) if actor and actor["role"] == "viewer" else send)
        finally:
            ledger.ACTOR.reset(tok)


def _cookie(header: str, name: str) -> str | None:
    for part in header.split(";"):
        k, _, v = part.strip().partition("=")
        if k == name and v:
            return v
    return None


def _viewer_send(send):
    """Wrap send: a JSON body is buffered and sent without spend keys; an event stream is filtered line by line."""
    state: dict = {"start": None, "kind": None, "buf": b"", "rest": b""}

    async def out(msg):
        if msg["type"] == "http.response.start":
            ctype = dict((k.lower(), v) for k, v in msg.get("headers") or []).get(b"content-type", b"")
            state["kind"] = "json" if b"json" in ctype else "sse" if b"event-stream" in ctype else None
            if state["kind"] == "json":
                state["start"] = msg  # sent with the final length
                return
            return await send(msg)
        if msg["type"] != "http.response.body" or state["kind"] is None:
            return await send(msg)
        if state["kind"] == "json":
            state["buf"] += msg.get("body", b"")
            if msg.get("more_body"):
                return
            try:
                body = json.dumps(hide_spend(json.loads(state["buf"] or b"null"), "viewer")).encode()
            except ValueError:
                body = state["buf"]
            start = dict(state["start"])
            start["headers"] = [(k, v) for k, v in start.get("headers") or [] if k.lower() != b"content-length"] + \
                               [(b"content-length", str(len(body)).encode())]
            await send(start)
            return await send({"type": "http.response.body", "body": body})
        data = state["rest"] + msg.get("body", b"")
        lines = data.split(b"\n")
        state["rest"] = lines.pop() if msg.get("more_body") else b""
        fixed = []
        for ln in lines:
            if ln.startswith(b"data:"):
                try:
                    ln = b"data: " + json.dumps(hide_spend(json.loads(ln[5:].strip()), "viewer")).encode()
                except ValueError:
                    pass
            fixed.append(ln)
        body = b"\n".join(fixed) + (b"\n" if msg.get("more_body") and fixed else b"")
        await send({**msg, "body": body})

    return out
