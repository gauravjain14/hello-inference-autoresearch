"""The benchmark's own requests for a profile job are built on CPU before any GPU lease, once per (model, revision,
context, targets, harness, builder) and reused from the volume after (Inkling run 3: each profile job held its GPU
268-548 s while the CPU step ran inside the lease)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from arc import orchestrator as O
from arc.spec import RunSpec

ROOT = Path(__file__).resolve().parents[2]
PARAMS = {"job": "A", "tag": "A-1", "context": 1_048_576, "max_batch": 32, "steps": 40, "prompts": "agentx",
          "only": ["D4"], "shapes": {"D4": [{"batch": 6, "prompt_tokens": 169690}, {"batch": 6, "prompt_tokens": 108854}]}}


def _module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Volume:
    """The results volume's prompt cache, as agentx_prompts_app.build keeps it: <key>.json, built once."""

    def __init__(self, ap):
        self.ap, self.files, self.builds = ap, {}, 0

    def prompt_file(self, repo, revision, context, targets):
        key = self.ap.cache_key(repo, revision, context, targets)
        if key in self.files:
            return {**self.files[key], "cache": "hit", "key": key}
        self.builds += 1
        self.files[key] = {"rc": 0, "file": f"/results/prompts/agentx/{key[:16]}.json", "sha256": key, "targets": {}}
        return {**self.files[key], "cache": "built", "key": key}


def test_the_cache_key_is_the_inputs_and_nothing_else():
    ap = pytest.importorskip("infra.launcher.agentx_prompts_app")
    t = [{"id": "512", "tokens": 512, "n": 6}, {"id": "100000", "tokens": 100000, "n": 1}]
    k = ap.cache_key("m/M", "rev", 1_048_576, t)
    assert k == ap.cache_key("m/M", "rev", 1_048_576, list(reversed(t)))  # order does not matter
    assert k != ap.cache_key("m/M", "rev", 262_144, t) and k != ap.cache_key("m/M", "rev2", 1_048_576, t)
    assert k != ap.cache_key("m/M", "rev", 1_048_576, [{**t[0], "n": 7}, t[1]])


def test_a_profile_job_builds_its_prompts_before_the_lease_and_a_second_job_reuses_them(monkeypatch, tmp_path):
    ap = pytest.importorskip("infra.launcher.agentx_prompts_app")
    from infra.launcher import job as J

    vol = Volume(ap)
    monkeypatch.setattr(ap, "prompt_file", vol.prompt_file)
    o = O.Orchestrator.__new__(O.Orchestrator)
    o.spec = RunSpec(model="deepseek-ai/DeepSeek-V4.1-Flash", hardware={"gpu": "H200", "count": 4})
    calls = []

    def job_once(name, params, tag, gpu=True):
        calls.append((name, gpu, dict(params)))
        if name == "profile_prompts":
            return J.job_profile_prompts("r", o.spec, params)
        if params.get("prompts") == "agentx":  # the file exists before the lease is asked for
            assert params["prompt_build"]["file"].startswith("/results/prompts/agentx/")
        return {"tag": tag}

    o._job_once = job_once
    o.job("profile", PARAMS, "A-1")
    o.job("profile", {**PARAMS, "tag": "A-2"}, "A-2")
    assert [(n, g) for n, g, _ in calls] == [("profile_prompts", False), ("profile", True)] * 2  # CPU step, then the lease
    assert vol.builds == 1  # the second job reused the file
    assert calls[1][2]["prompt_build"]["cache"] == "built" and calls[3][2]["prompt_build"]["cache"] == "hit"
    assert calls[1][2]["prompt_build"]["file"] == calls[3][2]["prompt_build"]["file"]
    calls.clear()
    o.job("profile", {**PARAMS, "prompts": None}, "A-3")  # plain-text prompts: no CPU step
    assert [n for n, _, _ in calls] == ["profile"]


def test_saved_job_builds_the_prompts_before_it_waits_or_leases(monkeypatch, tmp_path):
    S = _module("saved_job_under_test", "infra/launcher/saved_job.py")
    params = tmp_path / "T-1A.json"
    params.write_text(json.dumps({**PARAMS, "spec": {"model": "m/M"}}))
    order = []

    def fake_run(argv, cwd=None, env=None):
        order.append("prompts")
        out = Path(argv[argv.index("--out") + 1])
        out.write_text(json.dumps({"prompt_build": {"file": "/results/prompts/agentx/x.json", "cache": "hit"}}))
        return type("R", (), {"returncode": 0})()

    import subprocess
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(S, "wait_behind", lambda *a, **k: order.append("queue") or [])
    import arc.lease_low as LL

    def fake_lease(argv, gpus, label, **kw):
        run_params = Path(argv[argv.index("--params") + 1])
        order.append(("lease", run_params.name, json.loads(run_params.read_text())["prompt_build"]["cache"], label))
        return 0

    monkeypatch.setattr(LL, "run_yielding", fake_lease)
    monkeypatch.setattr(sys, "argv", ["saved_job", "profile", "r", str(params), "--gpus", "4", "--after", "x"])
    S.main()
    assert order == ["prompts", "queue", ("lease", "T-1A.run.json", "hit", "saved-r-T-1A")]
    assert "prompt_build" not in json.loads(params.read_text())  # the saved params stay as saved before the run
