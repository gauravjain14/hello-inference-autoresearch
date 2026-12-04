"""A release's serving app (infra/launcher/serve_app.py): the traffic-recording settings its container gets."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("modal")
REPO = Path(__file__).resolve().parents[2]
REL = {"version": "rel-0123456789ab", "model": "openai/gpt-oss-20b", "resin_model": "gpt_oss_20b", "line": "run-1",
       "checkpoint_revision": "abc", "engine_commit": "c" * 40,
       "measured_config": {"max_batch": 64, "env": {"X": 1, "RESIN_TELEMETRY_DIR": "/elsewhere"}}}
# What the deploy defines, then the same module loaded as the container loads it: without the deployer's environment.
SCRIPT = """
import importlib, json, os, modal
import infra.launcher.serve_app as s
def seen(s):
    cfg, env = s.worker_config(s._CONF, "/ckpt", "/tmp/w")
    return {"env": env, "engine": cfg["engine"], "volumes": sorted(s.VOLUMES), "secrets": len(s.SECRETS),
            "port": cfg["port"], "host": cfg["host"], "behind_keys": s.PUBLIC_BEHIND_KEYS, "app": s.APP}
out = {"deploy": seen(s)}
for k in ("ARC_RELEASE_FILE", "RESIN_TELEMETRY", "ARC_TELEMETRY_SALT_SECRET", "RESIN_TELEMETRY_SALT"):
    os.environ.pop(k, None)
os.environ["ARC_RELEASE_CONF"] = json.dumps(s._CONF, sort_keys=True)
modal.is_local = lambda: False
out["container"] = seen(importlib.reload(s))
out["baked"] = os.environ["ARC_RELEASE_CONF"]
print("OUT" + json.dumps(out))
"""


def _load(tmp_path, **env):
    f = tmp_path / "release.json"
    f.write_text(json.dumps(REL))
    base = {k: v for k, v in os.environ.items() if not k.startswith(("RESIN_TELEMETRY", "ARC_TELEMETRY"))}
    p = subprocess.run([sys.executable, "-c", SCRIPT], cwd=REPO, capture_output=True, text=True, timeout=120,
                       env={**base, "PYTHONPATH": str(REPO), "ARC_RELEASE_FILE": str(f), **env})
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(next(ln[3:] for ln in p.stdout.splitlines() if ln.startswith("OUT")))


def test_recording_is_on_in_the_lines_folder_and_names_the_release(tmp_path):
    out = _load(tmp_path)
    env = out["deploy"]["env"]
    assert env["RESIN_TELEMETRY_DIR"] == "/telemetry/run-1"  # the measured config's env can't move it
    assert env["RESIN_TELEMETRY"] == "1"
    assert env["RESIN_SETTINGS_ID"] == REL["version"] and env["RESIN_ENGINE_COMMIT"] == REL["engine_commit"]
    assert env["X"] == "1" and out["deploy"]["engine"] == {"max_batch": 64}
    assert "/telemetry" in out["deploy"]["volumes"] and out["deploy"]["secrets"] == 0
    assert out["container"] == out["deploy"]


def test_recording_off_has_no_folder_and_the_container_agrees(tmp_path):
    out = _load(tmp_path, RESIN_TELEMETRY="0", ARC_TELEMETRY_SALT_SECRET="arc-salt")
    assert out["deploy"]["env"]["RESIN_TELEMETRY"] == "0" and "/telemetry" not in out["deploy"]["volumes"]
    assert out["deploy"]["secrets"] == 0
    assert out["container"] == out["deploy"]


def test_the_salt_comes_from_a_secret_and_is_never_in_the_image(tmp_path):
    out = _load(tmp_path, ARC_TELEMETRY_SALT_SECRET="arc-salt", RESIN_TELEMETRY_SALT="pepper",
                RESIN_TELEMETRY_CONTENT="2")
    assert out["deploy"]["secrets"] == 1 and out["container"] == out["deploy"]
    assert "pepper" not in json.dumps(out)
    assert "RESIN_TELEMETRY_CONTENT" not in json.dumps(out)


def test_the_launch_endpoint_moves_the_engine_to_loopback_behind_the_key_door_and_the_container_agrees(tmp_path):
    from infra.launcher import gateway
    price = gateway.cost_card(5.906, "b", 4889.6, "m")
    out = _load(tmp_path, ARC_SERVE_GATEWAY="1", ARC_SERVE_PRICE=json.dumps(price))
    d = out["deploy"]
    assert d["behind_keys"] is True and (d["host"], d["port"]) == ("127.0.0.1", 18101) and "/gateway" in d["volumes"]
    assert out["container"] == d and json.loads(out["baked"])["price"] == price
    plain = _load(tmp_path)["deploy"]
    assert plain["behind_keys"] is False and plain["host"] == "0.0.0.0" and "/gateway" not in plain["volumes"]


def test_the_release_names_its_own_size_and_idle_window(tmp_path):
    rel = {**REL, "serving": {"min_containers": 1, "max_containers": 1, "scaledown_s": 120}}
    (tmp_path / "release.json").write_text(json.dumps(rel))
    base = {k: v for k, v in os.environ.items() if not k.startswith(("RESIN_TELEMETRY", "ARC_TELEMETRY", "ARC_SERVE"))}
    code = ("import json, infra.launcher.serve_app as s; print('OUT' + json.dumps({k: s._CONF[k] for k in "
            "('min_containers', 'max_containers', 'scaledown_s')}))")
    p = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120,
                       env={**base, "PYTHONPATH": str(REPO), "ARC_RELEASE_FILE": str(tmp_path / "release.json"),
                            "ARC_SERVE_MIN": "0"})
    assert p.returncode == 0, p.stderr[-1500:]
    got = json.loads(next(ln[3:] for ln in p.stdout.splitlines() if ln.startswith("OUT")))
    assert got == {"min_containers": 1, "max_containers": 1, "scaledown_s": 120}  # the release's, not the environment's



def test_a_launch_is_deployed_under_its_stable_name_and_a_private_test_under_its_own(tmp_path):
    assert _load(tmp_path, ARC_SERVE_APP="arc-inkling-2-mini")["container"]["app"] == "arc-inkling-2-mini"
    assert _load(tmp_path)["deploy"]["app"] == "arc-" + REL["version"]


def test_a_host_tier_release_asks_for_its_tier_on_top_of_the_usual_memory_and_reads_back_every_switch(tmp_path):
    rel = {**REL, "measured_config": {"max_batch": 32, "prefix_cache_storage_gb": 100,
                                      "prefix_cache_storage_policy": "write_through",
                                      "env": {"RESIN_RETRACT_RESTORE": "1",
                                              "ARC_MOE_TUNING_TABLE": "inkling2_h200_humming-0.1.19.json"}}}
    (tmp_path / "release.json").write_text(json.dumps(rel))
    base = {k: v for k, v in os.environ.items() if not k.startswith(("RESIN_TELEMETRY", "ARC_TELEMETRY", "ARC_SERVE"))}
    code = ("import json, infra.launcher.serve_app as s; cfg, env = s.worker_config(s._CONF, '/ckpt', '/tmp/w'); "
            "print('OUT' + json.dumps({'memory': list(s.MEMORY), 'flags': cfg['flags'], 'engine': cfg['engine']}))")
    p = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120,
                       env={**base, "PYTHONPATH": str(REPO), "ARC_RELEASE_FILE": str(tmp_path / "release.json")})
    assert p.returncode == 0, p.stderr[-1500:]
    got = json.loads(next(ln[3:] for ln in p.stdout.splitlines() if ln.startswith("OUT")))
    assert got["memory"] == [65536 + 102400, 196608 + 102400]  # as the scored load's container (resin_app.MEMORY)
    assert got["flags"] == {"RESIN_RETRACT_RESTORE": "1", "ARC_MOE_TUNING_TABLE": "inkling2_h200_humming-0.1.19.json"}
    assert got["engine"]["prefix_cache_storage_gb"] == 100 and "env" not in got["engine"]


def test_a_no_wake_deploy_of_a_warm_release_keeps_no_container_warm(tmp_path):
    rel = {**REL, "serving": {"min_containers": 1, "max_containers": 1, "scaledown_s": 900}}
    (tmp_path / "release.json").write_text(json.dumps(rel))
    base = {k: v for k, v in os.environ.items() if not k.startswith(("RESIN_TELEMETRY", "ARC_TELEMETRY", "ARC_SERVE"))}
    code = "import json, infra.launcher.serve_app as s; print('OUT' + json.dumps(s._CONF['min_containers']))"
    for env, want in (({}, 1), ({"ARC_SERVE_NO_WAKE": "1"}, 0)):
        p = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=120,
                           env={**base, "PYTHONPATH": str(REPO), "ARC_RELEASE_FILE": str(tmp_path / "release.json"), **env})
        assert p.returncode == 0, p.stderr[-1500:]
        assert json.loads(next(ln[3:] for ln in p.stdout.splitlines() if ln.startswith("OUT"))) == want
