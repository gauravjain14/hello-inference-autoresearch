"""No public endpoint without auth: every Modal web endpoint in the repository requires Modal's proxy auth."""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SERVER = "server"  # app.server(...): Modal requires credentials unless it is told unauthenticated=True
WEB = (SERVER, "web_server", "fastapi_endpoint", "web_endpoint", "asgi_app", "wsgi_app")
# The one server Modal lets through without its own credentials: the launch endpoint, whose every path but /health and
# /v1/pricing needs one of its own keys (infra/launcher/gateway.py; arc/tests/test_gateway.py refuses the rest), and
# only when the deployer turned that door on (serve_app.PUBLIC_BEHIND_KEYS)
BEHIND_KEYS = {("infra/launcher/serve_app.py", "PUBLIC_BEHIND_KEYS")}


def _endpoints():
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"], cwd=REPO,
                           capture_output=True, text=True, check=True).stdout.split()
    for rel in files:
        try:
            tree = ast.parse((REPO / rel).read_text())
        except (OSError, SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in WEB:
                if node.func.attr != SERVER or getattr(node.func.value, "id", "") == "app":
                    yield rel, node


def test_every_modal_web_endpoint_requires_proxy_auth():
    found, public = [], []
    for rel, call in _endpoints():
        found.append(rel)
        kw = {k.arg: k.value for k in call.keywords}
        server = call.func.attr == SERVER
        v = kw.get("unauthenticated" if server else "requires_proxy_auth")
        if (rel, ast.unparse(v) if v is not None else None) in BEHIND_KEYS:
            continue
        if not (isinstance(v, ast.Constant) and v.value is (not server)):  # server: stated False; the others: stated True
            public.append(f"{rel}:{call.lineno}")
    assert "engine/resin/deploy/modal_serve.py" in found and "infra/launcher/serve_app.py" in found
    assert not public, f"web endpoints that could answer without credentials: {public}"
