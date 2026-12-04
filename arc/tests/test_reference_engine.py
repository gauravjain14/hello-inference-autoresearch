"""Reference-engine resolution (arc/reference_engine.py, Orchestrator.resolve_reference): a run finds the image whose
engine loads its model, on CPU, before it takes a GPU; plus the read-time cause of a failed phase and plan errata."""
from __future__ import annotations

import json

from arc import reference_engine as R
from arc.tests.test_acceptance_dsv41 import _script, home  # noqa: F401  (the fixture)

INKLING_LOG = """[transformers] You are using a model of type `inkling2_loop` to instantiate a model of type ``.
RuntimeError: vllm exited rc=1:
pydantic_core._pydantic_core.ValidationError: 1 validation error for ModelConfig
  Value error, The checkpoint you are trying to load has model type `inkling2_loop` but Transformers does not recognize this architecture. This could be because of an issue with the checkpoint.
[job 16:10:37] reference FAILED: RuntimeError: vllm exited rc=1:
"""


class F:  # a knowledge-base finding, as kb.load gives it
    def __init__(self, fid, structured, date="2026-12-02"):
        self.id, self.structured, self.date = fid, structured, date


def test_the_ladder_starts_with_what_the_kb_learned_and_ends_with_sglang():
    kb = [F("reference-inkling2_loop-20261202", {"reference": {"model_type": "inkling2_loop",
                                                               "image": "vllm/vllm-openai:nightly@sha256:" + "a" * 64}})]
    rec = {"url": "https://recipes.vllm.ai/x/y", "images": ["vllm/vllm-openai:nightly", "vllm/vllm-openai:cu134-nightly"]}
    lad = R.ladder("x/y", "inkling2_loop", kb, rec)
    assert [(c["engine"], c["image"].split("@")[0]) for c in lad] == [
        ("vllm", "vllm/vllm-openai:nightly"), ("vllm", "vllm/vllm-openai:v0.33.0"),
        ("vllm", "vllm/vllm-openai:cu134-nightly"), ("transformers", "vllm/vllm-openai:nightly"),
        ("sglang", "lmsysorg/sglang:latest")]
    assert lad[0]["finding"] and lad[-1]["engine"] == "sglang"
    other = R.ladder("x/y", "qwen3", kb, {"images": []})  # another model type: the KB entry does not apply
    assert [(c["engine"], c["image"].split("@")[0]) for c in other] == [
        ("vllm", "vllm/vllm-openai:v0.33.0"), ("vllm", "vllm/vllm-openai:nightly"),
        ("transformers", "vllm/vllm-openai:nightly"), ("sglang", "lmsysorg/sglang:latest")]


def test_nightly_is_labelled_as_such():
    assert R.is_nightly("vllm/vllm-openai:nightly@sha256:" + "0" * 64, "0.35.1")
    assert R.is_nightly(R.PINNED.replace("v0.33.0", "latest"), "0.35.1.dev40+gabc1234")
    assert not R.is_nightly(R.PINNED, "0.33.0")


RESOLVE = r'''
import arc.orchestrator as om
from arc import reference_engine as R
R.recipe_images = lambda repo, timeout=20: {"url": "https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini",
                                            "images": ["vllm/vllm-openai:nightly"],
                                            "speculative_config": {"method": "dspark", "num_speculative_tokens": 7,
                                                                   "draft_sample_method": "probabilistic"}}
R.digest = lambda ref, timeout=20: ref if "@" in ref else ref + "@sha256:" + "b" * 64
om.kb.load = lambda *a, **k: []
o._model_type = lambda: "inkling2_loop"
calls = []
def job(name, params, tag, gpu=True):
    calls.append([name, params.get("image"), gpu])
    if "v0.33.0" in params["image"]:
        return {"ok": False, "version": "0.33.0", "cause": "ValueError: The checkpoint you are trying to load has model type `inkling2_loop` but Transformers does not recognize this architecture."}
    return {"ok": NIGHTLY_OK, "version": "0.35.1.dev40+gabc1234", "commit": "abc1234", "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForCausalLM"], "cause": None if NIGHTLY_OK else "no model class"}
o.job = job
try:
    sel = o.resolve_reference()
    out = {"sel": sel, "image": o.reference_image(), "bar": o.ref_params("agentx", {}),
           "oracle": o.ref_params("reference", {}), "other": o.ref_params("resin", {"x": 1})}
except om.Refused as e:
    out = {"refused": str(e)}
from arc import ledger
out["calls"] = calls
out["kinds"] = [r["kind"] for r in ledger.read(o.rid, "reference")]
out["kb"] = [r.get("finding", {}).get("structured") for r in ledger.read(o.rid, "kb") if r.get("kind") == "finding"]
out["decisions"] = [r["summary"] for r in ledger.read(o.rid, "decisions")]
print(json.dumps(out))
'''


def test_a_run_resolves_its_reference_engine_before_any_gpu(home):  # noqa: F811
    from arc.tests.test_launcher_dry import _create
    rid = _create(home, {"model": "thinkingmachines/Inkling-2-Mini", "dry_run": False, "workload": {"conc": [2, 4]}})
    res = _script(home, rid, "NIGHTLY_OK = True\n" + RESOLVE)
    assert [c[2] for c in res["calls"]] == [False, False]  # CPU checks only
    assert res["calls"][0][1].startswith("vllm/vllm-openai:v0.33.0@sha256:")
    sel = res["sel"]
    assert sel["image"] == "vllm/vllm-openai:nightly@sha256:" + "b" * 64 and res["image"] == sel["image"]
    assert sel["nightly"] and sel["version"] == "0.35.1.dev40+gabc1234" and sel["commit"] == "abc1234"
    assert "recipes.vllm.ai" in sel["source"]
    spec = '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
    assert sel["bar_serve_args"] == ["--speculative-config", spec]  # the bar runs the recipe's own drafter
    assert res["bar"] == {"ref_image": sel["image"], "ref_serve_args": ["--speculative-config", spec]}
    assert res["oracle"] == {"ref_image": sel["image"], "ref_engine": "vllm"}  # the oracle: the target alone
    assert res["other"] == {"x": 1}
    assert res["kinds"] == ["reference_candidate", "reference_candidate", "reference_engine"]
    assert any("Reference engine for inkling2_loop: vLLM 0.35.1.dev40+gabc1234 nightly" in d for d in res["decisions"])
    ref = res["kb"][0]["reference"]  # learned for the next run of this model type
    assert ref["model_type"] == "inkling2_loop" and ref["image"] == sel["image"] and ref["nightly"]


def test_no_engine_that_loads_the_model_refuses_the_run_with_every_cause(home):  # noqa: F811
    from arc.tests.test_launcher_dry import _create
    rid = _create(home, {"model": "thinkingmachines/Inkling-2-Mini", "dry_run": False, "workload": {"conc": [2]}})
    res = _script(home, rid, "NIGHTLY_OK = False\n" + RESOLVE)
    assert "no reference engine loads" in res["refused"] and "Transformers does not recognize" in res["refused"]
    assert "the reference jobs serve vLLM and Transformers only so far" in res["refused"]  # SGLang listed, not tried
    assert "(Transformers)" in res["refused"]  # the Transformers rung was tried too
    assert "reference_engine" not in res["kinds"]


def test_a_failed_phase_carries_its_real_cause_and_the_plan_its_errata(tmp_path, monkeypatch):
    from arc import runs
    monkeypatch.setattr(runs, "RUNS", tmp_path)
    (tmp_path / "r" / "jobs" / "reference").mkdir(parents=True)
    (tmp_path / "r" / "jobs" / "reference" / "job.log").write_text(INKLING_LOG)
    rec = {"summary": "RuntimeError: RuntimeError: vllm exited rc=1:\n.py:124] You can update Transformers"}
    assert runs.phase_cause("r", "reference", rec) == ("The checkpoint you are trying to load has model type "
                                                       "`inkling2_loop` but Transformers does not recognize this "
                                                       "architecture.")
    assert runs.phase_cause("r", "engine", {"summary": "KeyError: 'x'"}) == "'x'"
    plan = {"model": {"weights_gb": 48.9}}
    assert runs.plan_errata("r", plan, {"weights_gb": 20.16}) == [
        "Computed with a weight-size error (48.9 GB assumed, 20.2 GB actual); predictions understate KV capacity. "
        "Fixed for later runs."]
    assert runs.plan_errata("r", {"model": {"weights_gb": 20.2, "weights_source": "checkpoint"}},
                            {"weights_gb": 20.16}) == []
    assert runs.plan_errata("r", plan, None) == []
    json.dumps(runs.plan_errata("r", plan, {"weights_gb": 20.16}))


def test_the_recipes_drafter_is_read_and_used_only_when_it_ships_in_the_checkpoint():
    page = ('<pre>vllm serve thinkingmachines/Inkling-2-Mini \\ --speculative-config &#x27;{&quot;method&quot;:'
            '&quot;dspark&quot;,&quot;num_speculative_tokens&quot;:7}&#x27;</pre>')
    assert R.recipe_speculative(page) == {"method": "dspark", "num_speculative_tokens": 7}
    assert R.recipe_speculative("<pre>vllm serve x --max-model-len 8192</pre>") is None
    bundled = {"speculative_config": {"method": "dspark", "num_speculative_tokens": 7}}
    assert R.bar_serve_args(bundled, "x/y") == ["--speculative-config", '{"method":"dspark","num_speculative_tokens":7}']
    separate = {"speculative_config": {"method": "eagle3", "model": "someone/drafter", "num_speculative_tokens": 3}}
    assert R.bar_serve_args(separate, "x/y") == [] and "separate drafter model" in R.bar_note(separate, "x/y")


REUSE = r'''
from pathlib import Path
from arc import ledger, kb
import arc.orchestrator as om
o.mock_agents = False
o._revision = lambda: "ed40e7da625f594fc9c4990f5f66be24873c22d7"
IMG = "vllm/vllm-openai:nightly@sha256:" + "c" * 64
if MODE == "measure":
    o.rec("reference", "reference_engine", image=IMG, source="test", engine="vllm", version="0.35.0rc1",
          commit="abc", nightly=True, model_type="inkling2_loop", bar_serve_args=["--speculative-config", "{}"])
    d = Path(o.dir) / "artifacts" / "reference"
    d.mkdir(parents=True, exist_ok=True)
    (d / "oracle.json").write_text('{"ids": [1, 2]}')
    res = {"engine": "vllm 0.35.0rc1", "oracle_file": f"runs/{o.rid}/artifacts/reference/oracle.json", "prompts": 20}
    sha = o.rec("phases", "phase_done", phase="reference", result=res, summary="ref")
    o.after_phase("reference", res, sha)
    cal = {"points": [{"conc": 2, "tput_per_gpu": 100.0}]}
    sha = o.rec("phases", "phase_done", phase="calibration", result=cal, summary="cal")
    o.after_phase("calibration", cal, sha)
    print(json.dumps({"stored": [f.id for f in kb.load() if (f.structured or {}).get("reuse")]}))
else:
    o.rec("reference", "reference_engine", image=IMG, source="test", engine="vllm", version="0.35.0rc1",
          commit="abc", nightly=True, model_type="inkling2_loop", bar_serve_args=["--speculative-config", "{}"])
    ref = o.reused("reference", o.reference_params())  # as p_reference asks (the model's GSM8K limit is in the key)
    cal = o.reused("calibration", {"conc": o.spec.workload.conc, "duration_s": o.spec.workload.duration})
    of = (ref or {}).get("oracle_file")
    print(json.dumps({"ref": ref, "cal": cal, "copied": bool(of) and Path(om.ROOT / of).read_text() == '{"ids": [1, 2]}',
                      "kinds": [r["kind"] for r in ledger.read(o.rid, "reference")]}))
'''


def test_a_later_run_reuses_the_exact_same_reference_measurement(home):  # noqa: F811
    from arc.tests.test_launcher_dry import _create
    spec = {"model": "thinkingmachines/Inkling-2-Mini", "dry_run": False, "workload": {"conc": [2, 4]}}
    a = _create(home, spec)
    stored = _script(home, a, "MODE = 'measure'\n" + REUSE)["stored"]
    assert len(stored) == 2 and all(s.startswith("reuse-") for s in stored)
    b = _create(home, spec)
    res = _script(home, b, "MODE = 'reuse'\n" + REUSE)
    assert res["ref"]["reused_from"] == a and res["cal"]["reused_from"] == a and res["copied"]
    assert res["ref"]["oracle_file"] == f"runs/{b}/artifacts/reference/oracle.json"  # this run's own copy
    assert res["kinds"].count("reuse") == 2
    c = _create(home, {**spec, "workload": {"conc": [2, 4, 8]}})  # one more concurrency point: another key
    res = _script(home, c, "MODE = 'reuse'\n" + REUSE)
    assert res["ref"]["reused_from"] == a and res["cal"] is None and "reuse_miss" in res["kinds"]


def test_a_tampered_source_record_is_not_reused(home):  # noqa: F811
    import json as _json
    from arc.tests.test_launcher_dry import _create
    spec = {"model": "thinkingmachines/Inkling-2-Mini", "dry_run": False, "workload": {"conc": [2]}}
    a = _create(home, spec)
    _script(home, a, "MODE = 'measure'\n" + REUSE)
    p = home / "runs" / a / "ledger" / "phases.jsonl"
    rows = [_json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    for row in rows:
        if row["rec"].get("phase") == "reference":
            row["sha"] = "0" * 64  # the record no longer is what the finding cites
    p.write_text("\n".join(_json.dumps(r) for r in rows) + "\n")
    b = _create(home, spec)
    res = _script(home, b, "MODE = 'reuse'\n" + REUSE)
    assert res["ref"] is None and "reuse_skipped" in res["kinds"]


def test_the_harness_version_in_the_reuse_key_is_the_one_the_image_installs():
    from pathlib import Path
    from arc import reuse
    src = (Path(__file__).resolve().parents[2] / "infra" / "launcher" / "vllm_app.py").read_text()
    assert src.count(f"'{reuse.HARNESS}'") >= 2


def test_a_failed_vllm_start_reports_the_engines_own_error():
    """The API server's "Engine core initialization failed" only points back at the engine core's error, which sits
    earlier in the server log than the 4,000 characters the job used to keep (run 165005's calibration)."""
    from infra.launcher import vllm_app
    log = "\n".join(["(EngineCore pid=87) INFO loading weights"] * 50 + [
        "(EngineCore pid=87) ERROR 12-03 01:00:10 [core.py:812] EngineCore failed to start.",
        "(EngineCore pid=87) ERROR 12-03 01:00:10 [core.py:812] ValueError: dspark drafting does not support "
        "prefix caching with this model",
        "(APIServer pid=12) Traceback (most recent call last):"] + ["  File x"] * 300 + [
        "RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}"])
    cause = vllm_app._root_cause(log)
    assert "ValueError: dspark drafting does not support prefix caching" in cause
    assert "Engine core initialization failed" not in cause


MISSING = r'''
import arc.orchestrator as om
from arc import reference_engine as R, ledger
R.recipe_images = lambda repo, timeout=20: {"url": "https://recipes.vllm.ai/x/y", "images": [],
                                            "speculative_config": {"method": "dspark", "num_speculative_tokens": 7}}
R.digest = lambda ref, timeout=20: ref if "@" in ref else ref + "@sha256:" + "d" * 64
R.checkpoint_weight_files = lambda repo, rev: ["model-00001-of-00001.safetensors", "mtp.safetensors"]
om.kb.load = lambda *a, **k: []
o._model_type = lambda: "inkling2_loop"
calls = []
def job(name, params, tag, gpu=True):
    calls.append([name, params.get("need_files") or params.get("files")])
    if name == "servable":
        if "v0.33.0" in params["image"]:
            return {"ok": False, "cause": "ValueError: unknown model type"}
        return {"ok": True, "version": "0.35.1.dev40", "missing_files": ["mtp.safetensors"]}
    if name == "fetch_files":
        return {"files": {"mtp.safetensors": 635801416} if FETCH_OK else {}}
o.job = job
sel = o.resolve_reference()
print(json.dumps({"bar": sel["bar_serve_args"], "calls": calls,
                  "fetch": [r for r in ledger.read(o.rid, "reference") if r["kind"] == "reference_fetch"]}))
'''


def test_a_drafter_file_the_weights_phase_skipped_is_fetched_before_the_bar(home):  # noqa: F811
    from arc.tests.test_launcher_dry import _create
    rid = _create(home, {"model": "thinkingmachines/Inkling-2-Mini", "dry_run": False, "workload": {"conc": [2]}})
    res = _script(home, rid, "FETCH_OK = True\n" + MISSING)
    assert res["calls"][1] == ["servable", ["model-00001-of-00001.safetensors", "mtp.safetensors"]]
    assert ["fetch_files", ["mtp.safetensors"]] in res["calls"]
    assert res["bar"][0] == "--speculative-config" and res["fetch"][0]["missing_after"] == []
    rid2 = _create(home, {"model": "thinkingmachines/Inkling-2-Mini", "dry_run": False, "workload": {"conc": [2]}})
    res2 = _script(home, rid2, "FETCH_OK = False\n" + MISSING)
    assert res2["bar"] == [] and res2["fetch"][0]["missing_after"] == ["mtp.safetensors"]  # no drafter: the bar says so


DRAFTER = r'''
o.rec("reference", "reference_engine", image="x@sha256:" + "e" * 64, source="t", engine="vllm", version="v",
      commit=None, nightly=False, model_type="m", bar_serve_args=BAR)
o.rec("phases", "phase_done", phase="engine", result={"engine_config": {"draft_tokens": OURS}}, summary="e")
bar = [{"conc": 4, "tput_per_gpu": 1000.0, "p90_intvty": 50.0}]
ours = {4: {"conc": 4, "tput_per_gpu": 2500.0, "p90_intvty": 60.0}}
print(json.dumps(o._report_result(bar, ours, ours, {"verdict": "budget", "reason": "spent"})))
'''


def test_a_drafter_on_engine_is_never_headlined_against_a_drafter_off_bar(home):  # noqa: F811
    from arc.tests.test_launcher_dry import _create
    rid = _create(home, {"model": "thinkingmachines/Inkling-2-Mini", "dry_run": False, "workload": {"conc": [4]}})
    off = "\n".join(_script(home, rid, "BAR = []\nOURS = 7\n" + DRAFTER))
    assert "Not like for like" in off and "withheld (not like for like)" in off and "| met |" not in off
    rid2 = _create(home, {"model": "thinkingmachines/Inkling-2-Mini", "dry_run": False, "workload": {"conc": [4]}})
    on = "\n".join(_script(home, rid2, "BAR = ['--speculative-config', '{}']\nOURS = 7\n" + DRAFTER))
    assert "Not like for like" not in on and "| met |" in on


def test_the_served_context_is_part_of_the_key():
    """A bar served at 131,072 tokens skips longer traces; one served at 1,048,576 replays them: never the same key."""
    import json as _json
    from pathlib import Path
    from arc import reuse
    from arc.spec import RunSpec
    spec = RunSpec.model_validate({"model": "thinkingmachines/Inkling-2-Mini", "workload": {"conc": [2, 4]}})
    root = Path(__file__).resolve().parents[2]
    k1 = reuse.key("calibration", spec, "r", "img@sha256:" + "f" * 64, root, {}, [], 131072)
    k2 = reuse.key("calibration", spec, "r", "img@sha256:" + "f" * 64, root, {}, [], 1048576)
    assert reuse.key_sha(k1) != reuse.key_sha(k2)
    assert reuse.served_context({"serve_args": ["--port", "8000", "--max-model-len", "131072"]}) == 131072
    assert reuse.served_context({}) is None
    _json.dumps(k1)



CONTEXT = r'''
o.rec("reference", "reference_engine", image="x@sha256:" + "e" * 64, source="t", engine="vllm", version="v",
      commit=None, nightly=False, model_type="m", bar_serve_args=["--speculative-config", "{}"])
o.rec("phases", "phase_done", phase="calibration", result={"serve_args": ["--max-model-len", str(BAR_CTX)]}, summary="c")
o.rec("phases", "phase_done", phase="engine", result={"engine_config": {"draft_tokens": 7, "context": OURS_CTX}},
      summary="e")
bar = [{"conc": 4, "tput_per_gpu": 1000.0, "p90_intvty": 50.0, "requests": 40, "context_overflow": 19}]
ours = {4: {"conc": 4, "tput_per_gpu": 2500.0, "p90_intvty": 60.0, "requests": 40, "context_overflow": 0}}
print(json.dumps(o._report_result(bar, ours, ours, {"verdict": "budget", "reason": "spent"})
                 + o._report_context(bar, ours)))
'''


def test_the_report_states_both_contexts_and_skipped_traces_and_withholds_the_goal_when_they_differ(home):  # noqa: F811
    from arc.tests.test_launcher_dry import _create
    rid = _create(home, {"model": "thinkingmachines/Inkling-2-Mini", "dry_run": False, "workload": {"conc": [4]}})
    diff = "\n".join(_script(home, rid, "BAR_CTX = 131072\nOURS_CTX = 1048576\n" + CONTEXT))
    assert "bar served a 131,072-token context and our engine 1,048,576" in diff and "withheld" in diff
    assert "| 4 | 40, 19 | 40, 0 |" in diff
    rid2 = _create(home, {"model": "thinkingmachines/Inkling-2-Mini", "dry_run": False, "workload": {"conc": [4]}})
    same = "\n".join(_script(home, rid2, "BAR_CTX = 1048576\nOURS_CTX = 1048576\n" + CONTEXT))
    assert "1,048,576 tokens (the same)" in same and "| met |" in same
