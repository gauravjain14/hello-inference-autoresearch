"""The hardware bring-up phase (docs/hardware_bringup.md): a run measures its GPUs once, stores the numbers in the KB
as measured findings with evidence, reuses fresh ones, and its floors cite them. Dry runs never claim a measurement.

    nice /home/gaurav/anaconda3/bin/python -m pytest arc/tests/test_hardware_phase.py -q
"""
from __future__ import annotations

from arc.tests.test_acceptance_dsv41 import _script
from arc.tests.test_launcher_dry import _create, home  # noqa: F401  (the fixture)

FAKE_JOB = r'''
from arc import feasibility, mocks
feasibility._fetch = lambda model, revision: mocks.config_fixture(model)  # the bundled config: no network in tests
import json
from pathlib import Path
from arc import ledger
PROBE = {"schema": "hwprobe/1", "t": "2026-12-02T21:00:00-0800", "count": 2,
         "device": {"name": "NVIDIA H200", "cc": "9.0", "torch": "2.15.0"},
         "hbm": {"tbs": 4.2, "method": "device copy"},
         "gemm": {"bf16": {"supported": True, "tflops": 760.0, "method": "torch.matmul"},
                  "fp8": {"supported": True, "tflops": 1450.0, "method": "torch._scaled_mm"},
                  "fp4": {"supported": False, "why": "arch", "detail": "compute capability 9.0 has no fp4 tensor cores"}},
         "collectives": {"allreduce_gbs": 360.0, "alltoall_gbs": 300.0, "at_bytes": 268435456, "method": "nccl"}}
calls = []
def fake_job(name, params, tag, gpu=True):
    calls.append(name)
    d = ledger.ROOT / "runs" / o.rid / "artifacts" / "hwprobe"
    d.mkdir(parents=True, exist_ok=True)
    (d / "hwprobe.json").write_text(json.dumps(PROBE))
    return {"probe": PROBE, "artifact": str((d / "hwprobe.json").relative_to(ledger.ROOT)), "app_id": "ap-test"}
o.dry = False
o.mock_agents = False
o.job = fake_job
'''


def _spec(**hw):
    return {"model": "openai/gpt-oss-20b", "dry_run": True, "workload": {"conc": [8]},
            "hardware": {"gpu": "H200", "count": 2, **hw}}


def test_a_dry_run_records_a_sample_probe_and_claims_no_measurement(home):  # noqa: F811
    rid = _create(home, _spec())
    res = _script(home, rid, r'''
res, summary = o.p_hardware()
from arc import ledger
print(json.dumps({"sources": sorted({v["source"] for v in res["profile"].values()}), "summary": summary,
                  "stored": [r.get("stored") for r in ledger.read(o.rid, "kb")]}))
''')
    assert "measured" not in res["sources"] and "sample" in res["summary"]
    assert res["stored"] and not any(res["stored"])  # sample findings stay in the run's ledger, never in the KB


def test_the_probe_is_stored_as_kb_findings_and_floors_cite_them(home):  # noqa: F811
    rid = _create(home, _spec())
    res = _script(home, rid, FAKE_JOB + r'''
from arc import feasibility, mocks
feasibility._fetch = lambda model, revision: mocks.config_fixture(model)  # the bundled config: no network in tests
res, summary = o.p_hardware()
from arc import kb, ledger
ids = sorted(f.id for f in kb.load() if f.id.startswith("hw/h200"))
rows = __import__("arc.accounting", fromlist=["x"]).account(
    {"regimes": [{"batch": 8, "context_tokens": 4096, "wall_ms": 10.0, "gpu_busy_ms": 9.0, "kernels": []}]},
    {"weights_gb": 13.76, "kv_bytes_per_token": 49152}, o._cfg(), "H200", 2, hw=o.hw_profile())
print(json.dumps({"calls": calls, "ids": ids, "summary": summary, "profile": res["profile"],
                  "basis": {r["phase"]: r["basis"] for r in rows},
                  "evidence": [f.evidence for f in kb.load() if f.id == "hw/h200/hbm_tbs"][0]}))
''')
    assert res["calls"] == ["hwprobe"]
    assert res["ids"] == ["hw/h200/bf16_tflops", "hw/h200/fp4_tflops", "hw/h200/fp8_tflops", "hw/h200/hbm_tbs",
                          "hw/h200x2/allreduce_gbs", "hw/h200x2/alltoall_gbs"]
    p = res["profile"]
    assert p["hbm_tbs"]["value"] == 4.2 and p["hbm_tbs"]["source"] == "measured"
    assert p["fp4_tflops"]["value"] is None  # Hopper has no FP4 tensor cores: measured as absent
    assert "4.2 TB/s measured (KB hw/h200/hbm_tbs" in res["basis"]["weights (GEMM + MoE)"]
    assert "360 GB/s measured (KB hw/h200x2/allreduce_gbs" in res["basis"]["collectives"]
    kinds = sorted(e["kind"] for e in res["evidence"])
    assert kinds == ["artifact", "ledger"]


def test_fresh_kb_measurements_are_reused_without_a_gpu_job(home):  # noqa: F811
    first = _create(home, _spec())
    _script(home, first, FAKE_JOB + "o.p_hardware()\nprint(json.dumps({}))\n")
    rid = _create(home, _spec())
    res = _script(home, rid, FAKE_JOB + r'''
res, summary = o.p_hardware()
print(json.dumps({"calls": calls, "source": res["source"], "summary": summary,
                  "hbm": res["profile"]["hbm_tbs"]}))
''')
    assert res["calls"] == [] and res["source"] == "kb" and "reused" in res["summary"]
    assert res["hbm"]["source"] == "measured" and res["hbm"]["ref"] == "hw/h200/hbm_tbs"


def test_probe_always_measures_and_never_uses_the_labelled_datasheet(home):  # noqa: F811
    _script(home, _create(home, _spec()), FAKE_JOB + "o.p_hardware()\nprint(json.dumps({}))\n")
    always = _script(home, _create(home, _spec(probe="always")), FAKE_JOB + r'''
res, summary = o.p_hardware()
print(json.dumps({"calls": calls, "source": res["source"]}))
''')
    assert always == {"calls": ["hwprobe"], "source": "probe"}
    never = _script(home, _create(home, _spec(probe="never")), FAKE_JOB + r'''
res, summary = o.p_hardware()
print(json.dumps({"calls": calls, "source": res["source"], "hbm": res["profile"]["hbm_tbs"]["source"]}))
''')
    assert never == {"calls": [], "source": "datasheet", "hbm": "datasheet"}


def test_each_engine_stand_in_is_an_open_kernels_lever(home):  # noqa: F811
    rid = _create(home, {"model": "openai/gpt-oss-20b", "dry_run": True, "workload": {"conc": [8]},
                         "hardware": {"gpu": "B200", "count": 1}})
    res = _script(home, rid, r'''
o.rec("phases", "phase_done", phase="feasibility", result={"resin": {"supported": True, "standins": [
    {"op": "moe", "native": "FlashInfer CUTLASS SM90 MXFP4 MoE", "standin": "torch MXFP4->BF16 experts",
     "lever": "Native SM100 MXFP4 MoE for gpt-oss (today: torch MXFP4->BF16 experts)"},
    {"op": "attention", "native": "FA4", "standin": "torch SDPA"}]}}, summary="test")
o.standin_levers()
o.standin_levers()  # once per stand-in, however often it runs
ps = [r for r in o.read("levers") if r.get("kind") == "lever_proposed"]
print(json.dumps([{k: r[k] for k in ("lever", "lane", "phase", "source")} for r in ps]))
''')
    assert [r["lane"] for r in res] == ["kernels", "kernels"]
    assert res[0]["lever"] == "Native SM100 MXFP4 MoE for gpt-oss (today: torch MXFP4->BF16 experts)"
    assert res[0]["phase"] == "weights (GEMM + MoE)" and res[1]["phase"] == "attention"
    assert "B200" in res[1]["lever"] and "stand-in" in res[0]["source"]


def test_a_failed_probe_falls_back_to_the_labelled_datasheet_and_the_run_goes_on(home):  # noqa: F811
    rid = _create(home, _spec(probe="always"))
    res = _script(home, rid, r'''
o.dry = False
o.mock_agents = False
o.job = lambda name, params, tag, gpu=True: {"error": "probe exited 1: CUDA error: an illegal instruction"}
res, summary = o.p_hardware()
print(json.dumps({"source": res["source"], "summary": summary, "hbm": res["profile"]["hbm_tbs"]["source"]}))
''')
    assert res["source"] == "datasheet" and res["hbm"] == "datasheet"
    assert "probe failed" in res["summary"] and "illegal instruction" in res["summary"]
