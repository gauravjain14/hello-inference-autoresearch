"""The release (arc/release.py): what is released, its id, the readiness probe, the canary rule and the records."""
from __future__ import annotations

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler

import pytest

from arc import ledger, release, signing
from arc.spec import RunSpec
from infra.launcher.router import _Server


def _git(cwd, *a):
    return subprocess.run(["git", *a], cwd=str(cwd), check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    _git(h, "init", "-q")
    for rel, text in (("engine/resin/uv.lock", "lock 1"), ("engine/resin/Cargo.lock", "c"),
                      ("engine/resin/pyproject.toml", "p"), ("infra/launcher/resin_app.py", "# image"),
                      ("infra/launcher/resin_worker.py", "# worker"), ("infra/launcher/serve_app.py", "# serve"),
                      ("arc_engine.json", json.dumps({"max_batch": 64}))):
        (h / rel).parent.mkdir(parents=True, exist_ok=True)
        (h / rel).write_text(text)
    _git(h, "add", "-A")
    _git(h, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c1")
    monkeypatch.setattr(ledger, "ROOT", h)
    signing.key(create=True)
    return h


def _commit(h, settings: dict | None = None, msg="next") -> str:
    if settings is not None:
        (h / "arc_engine.json").write_text(json.dumps(settings))
    else:
        (h / "notes.txt").write_text(msg)
    _git(h, "add", "-A")
    _git(h, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg)
    return _git(h, "rev-parse", "HEAD")


def _gate(commit, verdict="confirmed", lane="integration", merged=("lever a",), request="integration-r1", sign=True):
    g = {"kind": "gate_verdict", "request": request, "agent": "orchestrator", "lane": lane, "verdict": verdict,
         "commit": commit, "merged": list(merged), "rule": "practical-v1", "reason": "faster, no fidelity loss"}
    return signing.sign(g) if sign else g


def _reader(streams: dict):
    return lambda s: streams.get(s, [])


def _spec(**kw):
    return RunSpec(model="openai/gpt-oss-20b", **kw)


CFG = {"context": 8192, "max_batch": 64, "chunk": 8192, "gmu": 0.9, "env": {}}


def _phases(engine: dict | None = None, revision="abc123"):
    out = [{"kind": "phase_done", "phase": "weights", "result": {"revision": revision}},
           {"kind": "phase_done", "phase": "feasibility", "result": {"resin": {"name": "gpt-oss-20b"}}}]
    if engine is not None:
        out.append({"kind": "phase_done", "phase": "engine", "result": {"engine_config": CFG, **engine}})
    return out


def test_the_last_passing_integration_gate_is_released_with_every_gate_behind_it(home):
    c1 = _git(home, "rev-parse", "HEAD")
    c2 = _commit(home, {"max_batch": 128})
    c3 = _commit(home, {"max_batch": 256})
    gates = [_gate(c1, request="integration-r1"), _gate(c2, verdict="neutral", request="integration-r2"),
             _gate(c3, verdict="rejected", request="integration-r3", merged=())]
    loop = [{"kind": "integration", "commit": c, "result": {"engine_config": {**CFG, "max_batch": b}}}
            for c, b in ((c1, 64), (c2, 128))]
    assert not release.build("run1", _spec(), _reader({"gate": gates, "phases": _phases()}))["deployable"]
    rel = release.build("run1", _spec(), _reader({"gate": gates, "phases": _phases(), "loop": loop}))
    assert rel["deployable"] and rel["engine_commit"] == c2 and rel["measured_config"]["max_batch"] == 128
    assert rel["engine_settings"] == {"max_batch": 128}  # the settings as gated, read at that commit
    assert [g["request"] for g in rel["gates"]] == ["integration-r1", "integration-r2"]
    assert rel["checkpoint_revision"] == "abc123" and rel["image"]["locks"]["engine/resin/uv.lock"]
    assert rel["version"].startswith("rel-") and rel["version"] == release.build(
        "run1", _spec(), _reader({"gate": gates, "phases": _phases(), "loop": loop}))["version"]
    assert "stops at end of sequence" in rel["serving"]["note"] and rel["serving"]["auth"] == "modal_proxy"


def test_an_unsigned_or_forged_gate_is_never_released(home):
    c2 = _commit(home, {"max_batch": 128})
    forged = {**_gate(c2), "verdict": "confirmed", "commit": c2}
    forged["mac"] = "0" * 64
    for g in (_gate(c2, sign=False), forged):
        rel = release.build("run1", _spec(), _reader({"gate": [g], "phases": _phases()}))
        assert not rel["deployable"] and rel["version"] is None and "no gate passed" in rel["why"]


def test_the_template_engine_is_released_only_when_it_passed_its_fidelity_check(home):
    c1 = _git(home, "rev-parse", "HEAD")
    ok = release.build("r", _spec(), _reader({"phases": _phases({"engine_commit": c1, "fidelity": {"pass": True}})}))
    assert ok["deployable"] and ok["engine_commit"] == c1 and ok["gates"] == [] and "template" in ok["source"]
    bad = release.build("r", _spec(), _reader({"phases": _phases({"engine_commit": c1, "fidelity": {"pass": False}})}))
    assert not bad["deployable"] and "fidelity" in bad["why"]


def test_the_id_follows_engine_settings_and_checkpoint_not_the_gates_or_the_run(home):
    c1 = _git(home, "rev-parse", "HEAD")
    eng = {"engine_commit": c1, "fidelity": {"pass": True}}
    a = release.build("r1", _spec(), _reader({"phases": _phases(eng)}))["version"]
    assert release.build("r2", _spec(), _reader({"phases": _phases(eng)}))["version"] == a
    assert release.build("r1", _spec(), _reader({"phases": _phases(eng, revision="def456")}))["version"] != a
    assert release.build("r1", _spec(hardware={"gpu": "H100"}), _reader({"phases": _phases(eng)}))["version"] != a
    c2 = _commit(home, {"max_batch": 32})
    assert release.build("r1", _spec(), _reader({"phases": _phases({**eng, "engine_commit": c2})}))["version"] != a


# ---- readiness against a fake endpoint that enforces (or forgets) Modal's proxy auth -----------------------------
class Endpoint:
    def __init__(self, enforce=True, models=("openai/gpt-oss-20b",), completion=200, health=200):
        self.enforce, self.models, self.completion, self.health = enforce, list(models), completion, health
        ep = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, st, payload):
                data = json.dumps(payload).encode()
                self.send_response(st)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authed(self):
                return not ep.enforce or (self.headers.get("Modal-Key") == "k" and self.headers.get("Modal-Secret") == "s")

            def do_GET(self):
                if not self._authed():
                    return self._send(401, {"error": "missing proxy auth"})
                if self.path == "/health":
                    return self._send(ep.health, {"status": "ok"})
                return self._send(200, {"data": [{"id": m} for m in ep.models]})

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if not self._authed():
                    return self._send(401, {"error": "missing proxy auth"})
                return self._send(ep.completion, {"choices": [{"message": {"content": "OK"}}]}
                                  if ep.completion == 200 else {"error": "not ready"})

        self.server = _Server(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


AUTH = {"Modal-Key": "k", "Modal-Secret": "s"}


def test_a_ready_endpoint_passes_liveness_auth_and_readiness():
    ep = Endpoint()
    c = release.check(ep.url, AUTH, "openai/gpt-oss-20b")
    assert c["ok"] and c["liveness"]["ok"] and c["auth"]["status"] == 401 and c["ready"]["ok"]
    ep.server.shutdown()


def test_a_public_endpoint_fails_at_once_whatever_else_it_does():
    ep = Endpoint(enforce=False)
    w = release.wait_ready(ep.url, AUTH, "openai/gpt-oss-20b", timeout_s=3600, interval_s=60,
                           sleep=lambda s: pytest.fail("waited on a public endpoint"))
    assert not w["ok"] and not w["auth"]["ok"] and "public" in w["auth"]["why"]
    ep.server.shutdown()


def test_live_but_not_ready_is_not_ready():
    for ep in (Endpoint(completion=503), Endpoint(models=("other/model",))):
        c = release.check(ep.url, AUTH, "openai/gpt-oss-20b")
        assert c["liveness"]["ok"] and c["auth"]["ok"] and not c["ready"]["ok"] and not c["ok"]
        ep.server.shutdown()


def test_waiting_for_readiness_stops_at_the_timeout():
    ep = Endpoint(health=503)
    now = [0.0]
    w = release.wait_ready(ep.url, AUTH, "openai/gpt-oss-20b", timeout_s=30, interval_s=10,
                           clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    assert not w["ok"] and w["waited_s"] == 30 and not w["liveness"]["ok"]
    ep.server.shutdown()


def test_the_token_file_must_be_private(tmp_path):
    f = tmp_path / "serve_auth.json"
    with pytest.raises(FileNotFoundError, match="Proxy Auth Tokens"):
        release.auth_headers(f)
    f.write_text(json.dumps({"key": "wk-1", "secret": "ws-1"}))
    f.chmod(0o644)
    with pytest.raises(PermissionError):
        release.auth_headers(f)
    f.chmod(0o600)
    h, fp = release.auth_headers(f)
    assert h == {"Modal-Key": "wk-1", "Modal-Secret": "ws-1"} and len(fp) == 12 and "ws-1" not in fp


# ---- canary: docs/live_loop.md section 5 -------------------------------------------------------------------------
def test_the_canary_share_is_the_smallest_that_collects_n_min_per_window():
    assert release.canary_share(120, 2.0, 900, 0.5) == pytest.approx(120 / 1800, abs=1e-4)
    assert release.canary_share(120, 0.2, 900, 0.5) is None  # 120 of 180 a window: over the cap, "collecting"
    assert release.canary_share(120, 0.0, 900, 0.5) is None


W = {"trusted": True, "no_worse": True, "regression": False, "error_rate_higher": False, "crashed": False, "why": ""}


def test_the_canary_is_promoted_after_k_trusted_no_worse_windows_in_a_row():
    assert release.canary_step([W, W], 2)["action"] == "promote"
    assert release.canary_step([W, {**W, "trusted": False}, W], 2)["action"] == "continue"
    assert release.canary_step([W, {**W, "no_worse": False}, W, W], 2) == {
        "action": "promote", "window": 3, "why": "2 trusted windows in a row no worse than the current engine "
                                                 "(windows 2..3)"}


def test_the_canary_rolls_back_at_once_on_a_regression_errors_or_a_crash():
    for flag in ("regression", "error_rate_higher", "crashed"):
        got = release.canary_step([W, {**W, flag: True, "no_worse": False, "why": "p90 TTFT +14%"}], 2)
        assert got["action"] == "rollback" and got["window"] == 1 and "p90 TTFT" in got["why"]
    assert release.canary_step([{**W, "trusted": False, "regression": True}], 2)["action"] == "continue"
    assert release.canary_step([{**W, "trusted": False, "crashed": True}], 2)["action"] == "rollback"


# ---- records --------------------------------------------------------------------------------------------------
def test_alerts_carry_text_where_lane_p_reads_text_and_nothing_it_works_out():
    a = release.alert("rollback", "critical", "rel-0123456789ab", "Rolled back", "p90 TTFT +14%",
                      from_version="rel-0123456789ab", to_version="rel-ba9876543210", id="x", type="y", resolved=True)
    assert a["scope"] == "release:rel-0123456789ab" and a["app"] == "arc-rel-0123456789ab"
    assert not {"id", "type", "resolved"} & set(a)
    with pytest.raises(ValueError):
        release.alert("drift", "info", "rel-0", "t", "s")
    with pytest.raises(ValueError):
        release.alert("deploy", "info", "rel-0", "t", "s", ready_s=float("nan"))


def test_the_line_state_knows_the_current_release_and_a_deploy_in_progress():
    recs = [{"kind": "release_built", "version": "rel-a"}, {"kind": "deploy_started", "deploy": "d1", "version": "rel-a"},
            {"kind": "deploy_ready", "deploy": "d1", "version": "rel-a", "url": "u"},
            {"kind": "current", "version": "rel-a", "previous": None},
            {"kind": "deploy_started", "deploy": "d2", "version": "rel-b"}]
    st = release.state(_reader({"releases": recs}))
    assert st["current"] == "rel-a" and st["in_progress"]["deploy"] == "d2" and "rel-a" in st["ready"]
