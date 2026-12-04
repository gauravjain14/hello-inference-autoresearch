"""How this computer proves to Modal that it may call a deployed release.

Two ways, and both reach the same address:
- the owner's proxy token, when state/serve_auth.json holds one ({"key": "wk-...", "secret": "ws-..."}, mode 0600);
- otherwise the operator's own Modal login. Modal's client exchanges it for a token that works for one address for
  five minutes (what `modal curl` does), and it works for Modal Servers only (a *.modal.direct address).

No credential is ever created in the owner's account, and none is written to a file or a record: `how` names only the
way, plus the fingerprint of a proxy token's key.
"""
from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from arc import ledger

RENEW_S = 60  # a login token is renewed this long before it ends


def auth_headers(path: Path) -> tuple[dict, str]:
    """Modal proxy-auth headers from the owner's token file ({"key": ..., "secret": ...}, mode 0600), and the key's
    fingerprint for the records (the secret is never written anywhere)."""
    if not path.is_file():
        raise FileNotFoundError(f"no serving token at {path}: create a proxy auth token in Modal (workspace "
                                f"settings, Proxy Auth Tokens) and save {{\"key\": ..., \"secret\": ...}} there, mode 0600")
    if path.stat().st_mode & 0o077:
        raise PermissionError(f"{path} is readable by others: chmod 600 it")
    t = json.loads(path.read_text())
    return {"Modal-Key": t["key"], "Modal-Secret": t["secret"]}, hashlib.sha256(t["key"].encode()).hexdigest()[:12]


class Auth:
    """`headers(url)`: the headers a request to this release needs, always fresh. `how`: for the records."""

    def __init__(self, how: str, fixed: dict | None = None, login=None):
        self.how, self._fixed, self._login = how, fixed, login
        self._tokens: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()

    def headers(self, url: str) -> dict:
        if self._fixed is not None:
            return dict(self._fixed)
        host = urlsplit(url).hostname or ""
        with self._lock:
            tok, until = self._tokens.get(host, ("", 0.0))
            if time.time() >= until:
                tok = self._login(f"https://{host}")
                until = _expiry(tok) - RENEW_S
                self._tokens[host] = (tok, until)
        return {"Modal-Authorization": f"Bearer {tok}"}


def _expiry(token: str) -> float:
    try:
        p = token.split(".")[1]
        return float(json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)))["exp"])
    except (IndexError, ValueError, KeyError, TypeError):
        return time.time() + 120


def _login_token(url: str) -> str:
    from modal._utils.async_utils import synchronizer
    from modal.client import _Client
    from modal_proto import api_pb2

    @synchronizer.create_blocking
    async def ask() -> str:
        client = await _Client.from_env()
        return (await client.stub.CurlGetAuthToken(api_pb2.CurlAuthTokenRequest(url=url))).token
    return ask()


def serving_auth(path: Path | None = None) -> Auth:
    """The owner's proxy token when its file exists (a file others can read is an error, never skipped), else the
    operator's Modal login."""
    path = path or ledger.ROOT / "state" / "serve_auth.json"
    if path.exists():
        headers, fp = auth_headers(path)
        return Auth(f"proxy_token:{fp}", fixed=headers)
    return Auth("modal_login", login=_login_token)
