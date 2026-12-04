"""Exact-key reuse of a fixed-benchmark reference load (arc/fixed_bench_run.py reusable): the same measurement is never
taken twice, and a load that differs in any part of the key is never taken for it (the lead, 2026-12-03 ~21:00)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arc import fixed_bench_run as fbr
from arc.spec import RunSpec

MODEL, REV = "thinkingmachines/Inkling-2-Mini", "ed40e7da625f594fc9c4990f5f66be24873c22d7"


def _spec(**over) -> dict:
    d = {"model": MODEL, "revision": REV, "hardware": {"gpu": "H200", "count": 1},
         "workload": {"kind": "agentx", "mode": "official", "conc": [16]}}
    d.update(over)
    return RunSpec.model_validate(d).model_dump()


def _job(spec: dict) -> dict:
    return fbr.plan(spec, "vllm", "fixed", [16])[0]


def _source(home: Path, spec: dict, j: dict, *, start: dict | None = None, done: dict | None = None, files=True,
            code: Path | None = None) -> Path:
    """A fixed-benchmark run under `home` whose reference load ran exactly `j` (then changed by `start` and `done`); its
    files kept in `code` (the runner's own checkout; default: `home`)."""
    run = home / "runs" / "fixedbench-src"
    (run / "ledger").mkdir(parents=True)
    (run / "spec.json").write_text(json.dumps(spec))
    p = j["params"]
    s = {"kind": "load_start", "benchmark": "fixed", "engine": "vllm", "conc": 16, "server": j["server"],
         "file_sha256": p["file_sha256"], **(start or {})}
    d = {"t": "2026-12-03T20:20:20-0800", "kind": "load_done", "benchmark": "fixed", "engine": "vllm", "conc": 16,
         "error": None, "measured": "measured", "image": p["ref_image"], "gpus": ["NVIDIA H200"],
         "points": [{"conc": 16, "valid": True, "harness_valid": True, "tput_per_gpu": 10585.1}],
         "artifacts_dir": "runs/fixedbench-src/artifacts/agentx-fixed-c16", **(done or {})}
    (run / "ledger" / "benchmark.jsonl").write_text(
        "".join(json.dumps({"rec": r, "prev": "0", "sha": f"{i:064d}"}) + "\n" for i, r in enumerate((s, d))))
    if files:
        art = (code or home) / "runs" / "fixedbench-src" / "artifacts" / "agentx-fixed-c16" / "c16" / "aiperf_artifacts"
        art.mkdir(parents=True)
        for n in ("profile_export.jsonl", "profile_export_aiperf.json"):
            (art / n).write_text("{}\n")
    return run


def test_the_same_load_with_complete_records_is_reused_and_says_why(tmp_path):
    spec = _spec()
    j = _job(spec)
    _source(tmp_path, spec, j)
    got = fbr.reusable(spec, j, [tmp_path])
    assert got and got["source"]["run"] == "fixedbench-src" and got["source"]["index"] == 1
    assert set(got["matched"]) == {"model", "revision", "image", "server", "benchmark", "file_sha256", "conc", "gpu", "gpus"}
    assert got["record"]["points"][0]["tput_per_gpu"] == 10585.1


def test_a_run_that_named_no_revision_matches_the_commit_its_weights_phase_resolved(tmp_path):
    spec = _spec()
    j = _job(spec)
    _source(tmp_path, spec, j)
    unnamed = _spec(revision=None)
    assert fbr.reusable(unnamed, _job(unnamed), [tmp_path], revision=REV)
    assert fbr.reusable(unnamed, _job(unnamed), [tmp_path], revision="0" * 40) is None


def test_records_kept_in_another_checkout_of_the_runner_are_found(tmp_path, monkeypatch):
    spec = _spec()
    j = _job(spec)
    other = tmp_path / "runner-checkout"
    _source(tmp_path / "home", spec, j, code=other)
    monkeypatch.setattr(fbr, "_checkouts", lambda home: [Path(home), other])
    got = fbr.reusable(spec, j, [tmp_path / "home"])
    assert got and got["source"]["artifacts"] == str(other / "runs/fixedbench-src/artifacts/agentx-fixed-c16")


@pytest.mark.parametrize("field,change", [
    ("model", {"spec": {"model": "thinkingmachines/Inkling-2-Max"}}),
    ("revision", {"spec": {"revision": "1" * 40}}),
    ("image", {"done": {"image": "vllm/vllm-openai:nightly@sha256:" + "0" * 64}}),
    ("serving args", {"start": {"server": {"serve_args": ["--max-num-seqs", "64"], "serve_env": {}}}}),
    ("serving environment", {"start": {"server": "env"}}),
    ("benchmark name", {"done": {"benchmark": "v0"}}),
    ("benchmark file (harness version, seed, trace, warm-up, duration)", {"start": {"file_sha256": "f" * 64}}),
    ("load", {"start": {"conc": 64}, "done": {"conc": 64}}),
    ("GPU type", {"done": {"gpus": ["NVIDIA H100 80GB HBM3"]}}),
    ("GPU count", {"done": {"gpus": ["NVIDIA H200", "NVIDIA H200"]}}),
])
def test_a_load_that_differs_in_any_part_of_the_key_is_not_reused(tmp_path, field, change):
    spec = _spec()
    j = _job(spec)
    src_spec = {**spec, **change.get("spec", {})}
    start = dict(change.get("start", {}))
    if start.get("server") == "env":
        start["server"] = {**j["server"], "serve_env": {"VLLM_USE_V1": "0"}}
    _source(tmp_path, src_spec, j, start=start, done=change.get("done"))
    assert fbr.reusable(spec, j, [tmp_path]) is None, field


@pytest.mark.parametrize("why,change", [
    ("an error", {"done": {"error": "TypeError: x"}}),
    ("not measured", {"done": {"measured": "not measured"}}),
    ("invalid by the harness", {"done": {"points": [{"conc": 16, "valid": False, "harness_valid": False}]}}),
    ("no records on disk", {"files": False}),
])
def test_a_load_that_is_not_complete_and_valid_is_not_reused(tmp_path, why, change):
    spec = _spec()
    j = _job(spec)
    _source(tmp_path, spec, j, done=change.get("done"), files=change.get("files", True))
    assert fbr.reusable(spec, j, [tmp_path]) is None, why


# ---- reference reuse across checkouts (arc/orchestrator.py reused): a measurement the main checkout recorded counts ----
def _ref_finding(key: dict, run: str, sha: str):
    from arc import reuse
    return reuse.finding("reference", key, run, 0, sha)


def test_a_reference_recorded_only_in_the_main_checkout_is_reused_and_a_miss_says_which_field_differs(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from arc import kb, ledger
    from arc import orchestrator as om
    here, main = tmp_path / "here", tmp_path / "main"
    key = {"kind": "reference", "model": MODEL, "revision": REV, "image": "img@sha256:" + "a" * 64,
           "hardware": {"gpu": "H200", "count": 1}, "context": 1048576, "prompts_sha256": "p",
           "settings": {"k": 20, "accuracy_n": 1319, "gsm_max_tokens": 2048}}
    src = main / "runs" / "src"
    (src / "ledger").mkdir(parents=True)
    sha = "b" * 64
    res = {"engine": "vllm", "oracle_file": "runs/src/artifacts/reference/oracle.json"}
    (src / "ledger" / "phases.jsonl").write_text(json.dumps({"rec": {"kind": "phase_done", "phase": "reference",
                                                                      "result": res}, "prev": "0", "sha": sha}) + "\n")
    (src / "artifacts" / "reference").mkdir(parents=True)
    (src / "artifacts" / "reference" / "oracle.json").write_text("{}")
    monkeypatch.setattr(om, "ROOT", here)
    monkeypatch.setattr(om, "CANONICAL", main)
    monkeypatch.setattr(ledger, "ROOT", here)
    monkeypatch.setattr(kb, "load", lambda *a, **k: [])  # this checkout's knowledge base has nothing
    monkeypatch.setattr(om, "_findings_at", lambda home: [_ref_finding(key, "src", sha)] if home == main else [])
    recs = []
    o = SimpleNamespace(dry=False, rid="me", dir=here / "runs" / "me", reuse_key=lambda kind, params: dict(key),
                        rec=lambda stream, kind, **kw: recs.append({"kind": kind, **kw}))
    got = om.Orchestrator.reused(o, "reference", {})
    assert got and got["reused_from"] == "src" and (here / "runs/me/artifacts/reference/oracle.json").exists()
    # the same model with another GSM8K count is another measurement: a miss that names the field
    o.reuse_key = lambda kind, params: {**key, "settings": {**key["settings"], "accuracy_n": 200}}
    assert om.Orchestrator.reused(o, "reference", {}) is None
    miss = recs[-1]
    assert miss["kind"] == "reuse_miss" and miss["nearest"]["differs"] == ["settings.accuracy_n"]
    assert miss["nearest"]["values"]["settings.accuracy_n"] == [1319, 200]
