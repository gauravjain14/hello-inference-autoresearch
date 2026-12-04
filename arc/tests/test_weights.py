"""The weights input (docs/bringup_g1.md): gated or private repos through a Modal secret's name, or a checkpoint
directory on this machine or on the cache volume. The token itself never reaches the launcher.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_weights.py
"""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from arc.spec import RunSpec
from arc.tests.test_acceptance_dsv41 import _script, home  # noqa: F401 (home: the clone fixture)
from arc.tests.test_launcher_dry import _create

TOKEN = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz01234567"


def test_a_secret_name_is_recorded_and_the_default_is_anonymous():
    assert RunSpec(model="meta-llama/Llama-3.2-1B").weights.model_dump() == {"hf_token_secret": None, "path": None}
    s = RunSpec(model="meta-llama/Llama-3.2-1B", weights={"hf_token_secret": "huggingface-token"})
    assert s.model_dump()["weights"]["hf_token_secret"] == "huggingface-token"


def test_a_token_given_as_the_secret_name_is_refused_and_never_echoed():
    with pytest.raises(ValidationError) as e:
        RunSpec.model_validate({"model": "meta-llama/Llama-3.2-1B", "weights": {"hf_token_secret": TOKEN}})
    assert "name of a Modal secret" in str(e.value)
    for text in (str(e.value), e.value.json(), repr(e.value.errors())):
        assert TOKEN not in text and TOKEN[3:20] not in text


@pytest.mark.parametrize("weights", [{"path": "relative/dir"}, {"path": "arc-hf-cache:"}, {"path": "/a/../b"},
                                     {"path": "arc-hf-cache:/x/../../y"}, {"hf_token_secret": "has space"},
                                     {"path": "/models/x", "hf_token_secret": "huggingface-token"}])
def test_bad_weight_sources_are_refused(weights):
    with pytest.raises(ValidationError):
        RunSpec(model="acme/local-model", weights=weights)


def test_a_local_checkpoint_has_no_hugging_face_revision():
    with pytest.raises(ValidationError, match="revision"):
        RunSpec(model="acme/local-model", revision="main", weights={"path": "/models/x"})
    for path in ("/models/x", "arc-hf-cache:arc/weights/x"):
        assert RunSpec(model="acme/local-model", weights={"path": path}).weights.path == path


def test_the_manifest_sha_is_content_addressed_and_a_commit_hash_shape(tmp_path):
    from infra.launcher.fetch_app import manifest_sha
    a, b = tmp_path / "a", tmp_path / "b"
    for d, byte in ((a, b"\x01"), (b, b"\x02")):  # same names and sizes, different weights (a fine-tune)
        (d / "sub").mkdir(parents=True)
        (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (d / "sub" / "model.safetensors").write_bytes(byte * 1000)
    sa, sb = manifest_sha(str(a)), manifest_sha(str(b))
    assert sa != sb and len(sa) == 40 and all(c in "0123456789abcdef" for c in sa)
    assert manifest_sha(str(a)) == sa  # deterministic


def test_a_local_checkpoint_is_read_for_feasibility(tmp_path):
    from arc import feasibility
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama", "num_hidden_layers": 2}))
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"\0" * 300)
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"\0" * 200)
    (tmp_path / "original").mkdir()
    (tmp_path / "original" / "consolidated.safetensors").write_bytes(b"\0" * 999)  # a duplicate set: skipped
    cfg, meta = feasibility.local_checkpoint(str(tmp_path))
    assert cfg["model_type"] == "llama" and meta["weights_bytes"] == 500 and meta["safetensors_files"] == 2
    assert not meta["gated"]


def test_the_token_secret_reaches_only_the_fetch_app(monkeypatch):
    from infra.launcher import job
    spec = RunSpec(model="meta-llama/Llama-3.2-1B", hardware={"gpu": "H100"},
                   weights={"hf_token_secret": "huggingface-token"})
    for name in ("ARC_HF_SECRET", "ARC_JOB_APP", "ARC_JOB_GPU", "ARC_JOB_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    job._env("r1", "reference", spec, 600)
    assert "ARC_HF_SECRET" not in job.os.environ
    job._env("r1", "fetch", spec, 600)
    assert job.os.environ["ARC_HF_SECRET"] == "huggingface-token"


def test_a_local_checkpoints_revision_wins_over_a_registry_preset(tmp_path, monkeypatch):
    from infra.launcher import job
    monkeypatch.setattr(job, "HOME", tmp_path)  # a run's files live under ARC_HOME (job.HOME), whatever checkout runs the code
    (tmp_path / "runs" / "r1" / "artifacts" / "fetch").mkdir(parents=True)
    (tmp_path / "runs" / "r1" / "artifacts" / "fetch" / "fetch.json").write_text(
        json.dumps({"revision": "a" * 40, "max_position_embeddings": 4096}))
    spec = RunSpec(model="openai/gpt-oss-20b", weights={"path": "/models/gpt-oss-20b-copy"})
    assert job._model_meta(spec, "r1")["revision"] == "a" * 40  # not the preset's Hugging Face revision
    assert job._model_meta(RunSpec(model="openai/gpt-oss-20b"), "r1")["revision"] != "a" * 40


FEAS = r'''
import arc.orchestrator as om
from arc import feasibility
calls = []
def job(name, params, tag, gpu=True):
    calls.append([name, tag, gpu])
    return {"config": CFG, "meta": {"sha": "b" * 40, "gated": False, "safetensors_files": 1,
                                    "weights_bytes": 2_200_000_000}}
o.job = job
feasibility._fetch = lambda model, revision: ({}, {"sha": "c" * 40, "gated": True, "weights_bytes": 2_200_000_000})
res, summary = o.p_feasibility()
o.rec("phases", "phase_done", phase="feasibility", result=res, summary=summary)
print(json.dumps({"calls": calls, "fits": res["fits"], "config": res.get("config"), "model_type": o._model_type(),
                  "cfg_layers": o._cfg().get("num_hidden_layers")}))
'''


def _cfg_text() -> str:
    from arc.mocks import config_fixture
    return "CFG = " + repr(config_fixture("TinyLlama/TinyLlama-1.1B-Chat-v1.0")[0]) + "\n"


def test_a_gated_repo_is_read_through_the_token_secret_on_cpu(home):  # noqa: F811
    rid = _create(home, {"model": "meta-llama/Llama-3.2-1B-Instruct", "hardware": {"gpu": "H100"},
                         "weights": {"hf_token_secret": "huggingface-token"}})
    out = _script(home, rid, _cfg_text() + FEAS)
    assert out["calls"] == [["inspect", "inspect", False]]  # one CPU job, after the anonymous read found it gated
    assert out["fits"] and out["model_type"] == "llama" and out["cfg_layers"] == 22
    spec = json.loads((home / "runs" / rid / "spec.json").read_text())
    assert spec["weights"] == {"hf_token_secret": "huggingface-token", "path": None}  # the name, nothing else


def test_a_gated_repo_without_a_secret_is_refused_with_the_setting_to_use(home):  # noqa: F811
    rid = _create(home, {"model": "meta-llama/Llama-3.2-1B-Instruct", "hardware": {"gpu": "H100"}})
    out = _script(home, rid, _cfg_text() + FEAS.replace("res, summary = o.p_feasibility()", (
        "try:\n    o.p_feasibility()\nexcept om.Refused as e:\n    print(json.dumps({'refused': str(e)}))\n"
        "    raise SystemExit(0)\nres, summary = None, None")))
    assert "weights.hf_token_secret" in out["refused"] and "Modal secret" in out["refused"]


def test_a_local_folder_is_read_here_and_never_from_the_hub(home, tmp_path):  # noqa: F811
    from arc.mocks import config_fixture
    (tmp_path / "config.json").write_text(json.dumps(config_fixture("TinyLlama/TinyLlama-1.1B-Chat-v1.0")[0]))
    (tmp_path / "model.safetensors").write_bytes(b"\0" * 1000)
    rid = _create(home, {"model": "acme/tiny-finetune", "hardware": {"gpu": "H100"},
                         "weights": {"path": str(tmp_path)}})
    out = _script(home, rid, _cfg_text() + FEAS.replace("feasibility._fetch = ", "feasibility._unused = "))
    assert out["calls"] == [] and out["fits"] and out["config"]["model_type"] == "llama"


def test_a_jobs_files_go_to_arc_home_and_tests_that_run_a_job_point_it_elsewhere():
    """job.HOME is ARC_HOME (the records), job.ROOT the checkout whose code runs. Every test that runs a job function with
    files must set HOME to a scratch folder, or it writes into the real runs/ (it did on 2026-12-03, 12:02 to 12:43)."""
    import re
    from pathlib import Path

    from arc import ledger
    from infra.launcher import job
    assert job.HOME == ledger.ROOT
    for f in sorted(Path(__file__).parent.glob("test_*.py")):
        text = f.read_text()
        for m in re.finditer(r'monkeypatch\.setattr\((\w+), "ROOT", tmp_path\)', text):
            alias = m.group(1)
            if re.search(rf"(import job as {alias}\b|from infra\.launcher import job\b)", text) and alias in ("job", "J"):
                assert f'setattr({alias}, "HOME"' in text, f"{f.name}: patches {alias}.ROOT but not {alias}.HOME"
