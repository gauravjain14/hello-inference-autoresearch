"""API parity (arc/openapi.py): one OpenAPI 3.1 document for every route the app's screens use, with auth stated; it
fails when the frontend (app/src) calls a path the document does not have."""
from __future__ import annotations

import re
from pathlib import Path

from arc import openapi as O

ROOT = Path(__file__).resolve().parents[2]
CALL = re.compile(r"""["'`]/api/(v1|app)(/[^"'`?\s]*)""")


def frontend_calls() -> set[tuple[str, str]]:
    """(METHOD, path) of every call in app/src: /api/v1 and /api/app as the dev proxy rewrites them, ${...} as a path
    parameter; POST when the same call names method POST."""
    out = set()
    for f in sorted((ROOT / "app" / "src").rglob("*.ts*")):
        for ln in f.read_text(errors="replace").splitlines():
            for m in CALL.finditer(ln):
                path = "/" + m.group(1) + re.sub(r"\$\{[^}]*\}", "{p}", m.group(2))
                path = path.rstrip("/") or path
                if "{p}" in path.split("/")[-1] and path.split("/")[-1] != "{p}":
                    continue  # a path built from parts in one segment: not a route literal
                out.add(("POST" if re.search(r"method:\s*['\"]POST", ln) else "GET", path))
    return out


def _match(doc: dict, method: str, path: str) -> bool:
    segs = path.split("/")
    for p, ops in doc["paths"].items():
        ps = p.split("/")
        if len(ps) != len(segs) or method.lower() not in ops:
            if not (ps and ps[-1].startswith("{") and ps[-1].endswith(":path}") and len(segs) >= len(ps)):
                continue
        # a variable in the call matches any segment (/app/runs/${id}/${stage} is /app/runs/{rid}/v2 or v3); a variable
        # in the document matches any literal
        ok = all(a == b or b == "{p}" or a.startswith("{") for a, b in zip(ps, segs))
        if ok and method.lower() in ops:
            return True
    return False


def test_the_document_is_openapi_3_1_with_auth_on_every_operation():
    doc = O.document()
    assert doc["openapi"].startswith("3.1") and not doc["x-clashes"]
    for p, ops in doc["paths"].items():
        for m, op in ops.items():
            if m == "servers":
                continue
            assert "security" in op, (m, p)
            if O._token_param(op):
                assert {"operatorToken": []} in op["security"], (m, p)
            assert op.get("x-arc-role") in ("open", "viewer", "engineer", "admin"), (m, p)  # docs/accounts.md
    ep = doc["x-launch-endpoint"]
    assert ep["openapi"].startswith("3.1")
    assert ep["paths"]["/v1/chat/completions"]["post"]["security"] == [{"bearer": []}]
    assert ep["paths"]["/v1/pricing"]["get"]["security"] == []


def test_every_route_the_frontend_calls_is_in_the_document():
    doc = O.document()
    calls = frontend_calls()
    assert calls, "no call found in app/src: the pattern no longer matches how the frontend calls the APIs"
    missing = sorted(f"{m} {p}" for m, p in calls if not _match(doc, m, p))
    assert not missing, f"the frontend calls routes the OpenAPI document lacks: {missing}"


def test_the_launch_endpoints_routes_are_the_gateways_own():
    from infra.launcher import gateway
    routes = O.gateway_routes()
    assert set(gateway.FORWARD) | set(gateway.OPEN) <= set(routes)
    assert ("GET", "/v1/usage") in routes  # answered by the gateway itself, keyed
    ep = O.endpoint_document()
    for m, p in gateway.OPEN:
        assert ep["paths"][p][m.lower()]["security"] == [], (m, p)
    assert ep["paths"]["/v1/release"]["get"]["security"] == [{"bearer": []}]


def test_the_app_serves_it():
    from arc import app_api
    assert app_api.openapi_all()["paths"]["/app/capacity"]["get"]
