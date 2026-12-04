"""Model bring-up (docs/bringup_g1.md): a port lane's runner is read from the checkout being measured.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_bringup.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from arc.spec import RunSpec
from arc.tests.test_launcher_dry import _create, _env, _launch, _stream, _summary, home  # noqa: F401 (home: the clone fixture)
from infra.launcher import registry

REPO = Path(__file__).resolve().parents[2]
TINYLLAMA = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
PORTED = '''
MODEL_SPECS["tinyllama-1.1b-chat"] = ModelSpec(
    name="tinyllama-1.1b-chat",
    family="llama",
    checkpoint=Checkpoint(repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                          revision="fe8a4ea1ffedaf415f4da2f062534de366a451e6", directory="bf16"),
    gpu="H100",
    context_length=2048,
)
'''


def ported_checkout(tmp: Path) -> Path:
    """A checkout whose Resin registry has a runner for TinyLlama on H100 (what a port lane commits)."""
    dst = tmp / "engine" / "resin" / "deploy"
    shutil.copytree(REPO / "engine" / "resin" / "deploy", dst, ignore=shutil.ignore_patterns("__pycache__"))
    (dst / "models.py").write_text((dst / "models.py").read_text() + PORTED)
    return tmp


def test_the_registry_is_read_from_the_checkout_being_measured(tmp_path):
    assert not registry.resin_runner(TINYLLAMA, "H100", 1)["supported"]  # main has no Llama runner
    rr = registry.resin_runner(TINYLLAMA, "H100", 1, resin=ported_checkout(tmp_path) / "engine" / "resin")
    assert rr["supported"] and rr["name"] == "tinyllama-1.1b-chat" and rr["family"] == "llama"


def test_the_engine_job_picks_the_runner_of_its_source_checkout(tmp_path):
    from infra.launcher.job import _model_meta
    spec = RunSpec(model=TINYLLAMA, hardware={"gpu": "H100", "count": 1})
    assert not _model_meta(spec, "none")["resin"]["supported"]
    m = _model_meta(spec, "none", resin_src=str(ported_checkout(tmp_path)))
    assert m["resin"]["supported"] and m["resin"]["name"] == "tinyllama-1.1b-chat"
    assert m["revision"] == "fe8a4ea1ffedaf415f4da2f062534de366a451e6" and m["context"] == 2048


def test_the_mock_engine_job_needs_a_runner_in_its_checkout_like_the_real_one(tmp_path):
    from arc import mocks
    spec = RunSpec(model=TINYLLAMA, hardware={"gpu": "H100", "count": 1}, dry_run=True)
    feas = {"weights_gb": 2.2}
    unported = tmp_path / "unported"
    shutil.copytree(REPO / "engine" / "resin" / "deploy", unported / "engine" / "resin" / "deploy")
    res = mocks.resin(spec, feas, str(unported), [1], 0.1)
    assert "no Resin registry runner" in res["error"]
    res = mocks.resin(spec, feas, str(ported_checkout(tmp_path / "ported")), [1], 0.1)
    assert not res.get("error") and res["fidelity"]["kl_k3_mean"] > 0 and res["runner"] == "resin llama (mock)"


def test_a_dry_runs_sparse_checkout_holds_the_registry_and_the_port_notes():
    from arc import agents
    assert {"arc_levers", "docs/ports", "engine/resin/deploy"} <= set(agents.SPARSE)
    assert "docs/ports/port_$RID.md" in (REPO / "arc" / "briefs" / "port.md").read_text()


def test_a_dry_run_ports_a_llama_model_from_the_brief_with_no_human_commit(home):  # noqa: F811
    """The real run's own spec (docs/port_lane_real_run.json), dry."""
    import subprocess
    spec = json.loads((REPO / "docs" / "port_lane_real_run.json").read_text())
    assert spec["model"] == TINYLLAMA and not spec.get("dry_run")
    rid = _launch(home, {**spec, "dry_run": True})
    d = _summary(home, rid)
    eng = next(p for p in d["phases"] if p["name"] == "engine")
    assert eng["state"] == "done", eng
    starts = [r for r in _stream(home, rid, "agents") if r["kind"] == "agent_start" and r["lane"] == "port"]
    assert len(starts) == 1
    brief = (home / starts[0]["brief"]).read_text()
    assert brief.startswith(f"# Lane brief: port {TINYLLAMA} onto the template engine for 1x H100")
    assert "no Resin runner for TinyLlama" in brief
    gates = [r for r in _stream(home, rid, "gate") if r["kind"] == "gate_verdict" and r.get("lane") == "port"]
    assert len(gates) == 1 and gates[0]["verdict"] in ("confirmed", "neutral") and gates[0]["review"]["ok"]
    assert gates[0]["fidelity"]["pass"] and gates[0]["accuracy"]["pass"]
    done = next(r for r in _stream(home, rid, "phases") if r["kind"] == "phase_done" and r["phase"] == "engine")
    assert done["result"]["runner"] == "resin llama (mock)"
    # the port is on the integration branch: its notes and its registry entry, which the engine job then resolved
    integ = f"run/{rid}/integration"
    show = lambda path: subprocess.run(["git", "show", f"{integ}:{path}"], cwd=home, capture_output=True,  # noqa: E731
                                       text=True, check=True).stdout
    assert "| attention | 32 query heads, 4 KV heads (GQA), 22 layers |" in show(f"docs/ports/port_{rid}.md")
    assert "MODEL_SPECS['tinyllama-1-1b-chat-v1-0'] = ModelSpec(" in show("engine/resin/deploy/models.py")
    # the acceptance check the real run uses (docs/port_lane_real_run.md): every criterion, from the run's records
    out = subprocess.run([sys.executable, "-m", "arc.bringup", rid], cwd=home, env=_env(home), capture_output=True,
                         text=True)
    v = json.loads(out.stdout)
    assert out.returncode == 0 and v["pass"], v
    assert set(v["checks"]) == {"port_gate", "engine", "fidelity_band", "gsm8k_ci", "no_human_commit", "no_operator"}
    assert "inside the reference's A/B band" in v["checks"]["fidelity_band"]["why"]


def test_the_acceptance_check_fails_a_run_whose_port_never_passed(home):  # noqa: F811
    import subprocess
    rid = _create(home, {"model": TINYLLAMA, "hardware": {"gpu": "H100", "count": 1}, "dry_run": True})
    out = subprocess.run([sys.executable, "-m", "arc.bringup", rid], cwd=home, env=_env(home), capture_output=True,
                         text=True)
    v = json.loads(out.stdout)
    assert out.returncode == 1 and not v["pass"]
    assert not v["checks"]["port_gate"]["ok"] and not v["checks"]["no_human_commit"]["ok"]
