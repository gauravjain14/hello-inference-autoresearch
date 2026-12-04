"""Floors cite where their numbers came from: measured on these GPUs (the bring-up probe, via the KB), else the
datasheet, labelled; no guessed constants (docs/hardware_bringup.md)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from arc import accounting, hwprofile

FX = json.loads((Path(__file__).resolve().parents[1] / "planner" / "fixtures" / "gpt-oss-20b.json").read_text())
CFG = FX["config"]
FEAS = {"model": "openai/gpt-oss-20b", "weights_gb": FX["weights_bytes"] / 1e9, "host_gb": 0.0,
        "kv_bytes_per_token": 49152}
PROBE = {"t": "2026-12-02T21:00:00-0800", "device": {"name": "NVIDIA H200", "cc": "9.0", "torch": "2.15.0"},
         "hbm": {"tbs": 4.2, "method": "device copy"},
         "gemm": {"bf16": {"supported": True, "tflops": 760.0, "method": "torch.matmul"},
                  "fp8": {"supported": True, "tflops": 1450.0, "method": "torch._scaled_mm"},
                  "fp4": {"supported": False, "why": "arch", "detail": "compute capability 9.0 has no fp4 tensor cores"}},
         "collectives": {"allreduce_gbs": 360.0, "alltoall_gbs": 300.0, "at_bytes": 268435456, "method": "nccl"}}


def _measured(gpu="H200", count=2):
    ev = [{"kind": "artifact", "path": "runs/x/artifacts/hwprobe/hwprobe.json"}]
    recs = hwprofile.findings(PROBE, gpu, count, "hopper", ev, "test")
    return hwprofile.measured(gpu, count, 30, today=__import__("datetime").date(2026, 12, 2), recs=recs)


def test_probe_findings_round_trip_into_a_measured_profile():
    m = _measured()
    assert hwprofile.complete(m, 2)
    assert m["hbm_tbs"]["value"] == 4.2 and m["hbm_tbs"]["ref"] == "hw/h200/hbm_tbs"
    assert m["allreduce_gbs"]["ref"] == "hw/h200x2/allreduce_gbs"
    assert m["fp4_tflops"]["value"] is None  # the arch lacks it: measured as absent, never the datasheet's number
    prof = hwprofile.resolve("H200", 2, m)
    assert prof["fp4_tflops"]["source"] == "measured" and "no fp4 tensor cores" in prof["fp4_tflops"]["note"]


def test_stale_measurements_are_not_used():
    ev = [{"kind": "artifact", "path": "runs/x/artifacts/hwprobe/hwprobe.json"}]
    recs = hwprofile.findings(PROBE, "H200", 2, "hopper", ev, "test")
    assert hwprofile.measured("H200", 2, 30, today=__import__("datetime").date(2027, 2, 1), recs=recs) == {}


def test_weights_floor_uses_measured_bandwidth_and_cites_it():
    hw = hwprofile.resolve("H200", 1, _measured(count=1))
    fl = accounting.floors(FEAS, CFG, "H200", 1, batch=1, ctx=4096, hw=hw)
    sheet = accounting.floors(FEAS, CFG, "H200", 1, batch=1, ctx=4096)
    assert fl["weights (GEMM + MoE)"] == pytest.approx(sheet["weights (GEMM + MoE)"] * 4.8 / 4.2)
    assert "4.2 TB/s measured (KB hw/h200/hbm_tbs, 2026-12-02)" in fl["_basis"]
    assert hwprofile.DATASHEET in sheet["_basis"]


def test_moe_share_comes_from_the_model_not_a_constant():
    """gpt-oss-20b: routed experts are 74% of its bytes (MXFP4 experts, BF16 attention), not 90%."""
    from arc.planner import model as pm
    ms = pm.from_config("openai/gpt-oss-20b", CFG, FX["weights_bytes"])
    fl = accounting.floors(FEAS, CFG, "H200", 1, batch=1, ctx=0)
    frac = 1 - (1 - 4 / 32) ** 1
    want = (ms.dense_bytes + ms.routed_bytes * frac) / 4.8e12 * 1e3
    assert fl["weights (GEMM + MoE)"] == pytest.approx(want, rel=1e-6)


def test_collectives_use_the_measured_all_reduce_bandwidth():
    hw = hwprofile.resolve("H200", 2, _measured())
    fl = accounting.floors(FEAS, CFG, "H200", 2, batch=8, ctx=4096, hw=hw)
    ar = 2 * 24 * 8 * 2880 * 2 * 2 * (2 - 1) / 2
    assert fl["collectives"] == pytest.approx(ar / 360e9 * 1e3)
    assert "360 GB/s measured" in fl["_basis_collectives"]


def test_unknown_link_bandwidth_is_a_labelled_zero_floor_not_64_gbs():
    fl = accounting.floors(FEAS, CFG, "L40S", 2, batch=8, ctx=4096)  # PCIe cards: no scale-up link in the catalog
    assert fl["collectives"] == 0.0
    assert "unknown" in fl["_basis_collectives"] and "lower bound" in fl["_basis_collectives"]


def test_missing_hidden_size_is_not_guessed():
    cfg = {k: v for k, v in CFG.items() if k != "hidden_size"}
    fl = accounting.floors(FEAS, cfg, "H200", 2, batch=8, ctx=4096)
    assert fl["collectives"] == 0.0 and "hidden size" in fl["_basis_collectives"]


def test_unreadable_moe_config_counts_every_byte_as_routed_and_says_so():
    cfg = {"num_local_experts": 32, "num_experts_per_tok": 4}  # experts, but no shapes to size them with
    fl = accounting.floors(FEAS, cfg, "H200", 1, batch=1, ctx=0)
    assert fl["weights (GEMM + MoE)"] == pytest.approx(FX["weights_bytes"] * (4 / 32) / 4.8e12 * 1e3, rel=1e-3)
    assert "lower bound" in fl["_basis"]


def test_account_rows_cite_the_collectives_basis():
    step = {"regimes": [{"batch": 8, "context_tokens": 4096, "wall_ms": 10.0, "gpu_busy_ms": 9.0,
                         "kernels": [{"name": "nccl_all_reduce", "us_per_step": 500}]}]}
    hw = hwprofile.resolve("H200", 2, _measured())
    rows = accounting.account(step, FEAS, CFG, "H200", 2, hw=hw)
    coll = next(r for r in rows if r["phase"] == "collectives")
    assert "360 GB/s measured" in coll["basis"]


def test_feasibility_active_bytes_use_the_same_split():
    from arc import feasibility
    from arc.planner import model as pm
    ms = pm.from_config("openai/gpt-oss-20b", CFG, FX["weights_bytes"])
    got = feasibility.active_bytes_per_token(CFG, FX["weights_bytes"])
    assert got == pytest.approx(ms.dense_bytes + ms.routed_bytes * 4 / 32, rel=1e-6)


def test_past_one_domain_the_datasheet_floor_stays_a_lower_bound():
    """A hierarchical all-reduce sends only a 1/8 share over the NIC: the NIC's bandwidth would overstate the floor."""
    assert hwprofile.resolve("H200", 16, None)["allreduce_gbs"]["value"] == 450
