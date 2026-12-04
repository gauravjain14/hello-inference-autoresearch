"""GPU checks (sm90 + humming-kernels) behind the measured MoE tuning table and ARC_MOE_TILE_ROWS:

* every config Humming's heuristic list holds for the port's w13 and w2 GEMMs matches an fp32 reference GEMM on the
  same FP8 inputs and FP4 weights;
* configs in the same moe_tuning.reduction_class give bit-identical outputs (the assumption that lets a table swap
  them without changing what the engine computes); configs in another class are reported, not assumed;
* the whole layer gives the same output with the tile picked from the padded buffer or from the real routes, and
  with a table entry in place, wherever the two picks share a reduction class.

Real expert shapes (hidden 5120, intermediate 2304), 8 local experts of 32 so a run takes seconds."""

import json
import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="needs an sm90 GPU",
)
humming = pytest.importorskip("humming.forward")

from resin_models_cuda import moe_tuning  # noqa: E402

DIM, INTER, EXPERTS, LOCAL, START, TOPK = 5120, 2304, 32, 8, 8, 6
UNBOUNDED = moe_tuning.UNBOUNDED


def _dequant_fp4(packed, scale):
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                       device=packed.device)
    raw = packed.long()
    values = torch.stack((lut[raw & 15], lut[(raw >> 4) & 15]), -1).flatten(-2)
    return values * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)


def _dequant_fp8(q, scale):
    return (q.float().view(q.shape[0], -1, 128) * scale[..., None]).view(q.shape)


@pytest.fixture(scope="module")
def weights():
    g = torch.Generator(device="cuda").manual_seed(7)
    u8 = torch.uint8
    w13 = torch.randint(0, 256, (LOCAL, 2 * INTER, DIM // 2), generator=g, device="cuda", dtype=u8)
    s13 = torch.randint(118, 123, (LOCAL, 2 * INTER, DIM // 32), generator=g, device="cuda", dtype=u8)
    w2 = torch.randint(0, 256, (LOCAL, DIM, INTER // 2), generator=g, device="cuda", dtype=u8)
    s2 = torch.randint(118, 123, (LOCAL, DIM, INTER // 32), generator=g, device="cuda", dtype=u8)
    return w13, s13, w2, s2


def _experts(weights, monkeypatch, tile_rows="padded", table=None):
    from resin_models_cuda.deepseek_v41.vllm_moe import VllmHummingExperts

    monkeypatch.setenv("ARC_MOE_TILE_ROWS", tile_rows)
    if table is None:
        monkeypatch.delenv(moe_tuning.SETTING, raising=False)
    else:
        monkeypatch.setenv(moe_tuning.SETTING, table)
    w13, s13, w2, s2 = (t.clone() for t in weights)
    return VllmHummingExperts(w13, s13, w2, s2, start=START, num_experts=EXPERTS, swiglu_limit=10.0,
                              deterministic=True)


def _receive(real_rows, padded_rows, seed=0):
    """A fixed-capacity receive buffer: `real_rows` routed rows, the rest padding (id EXPERTS)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.zeros(padded_rows, DIM, dtype=torch.bfloat16, device="cuda")
    hidden[:real_rows] = torch.randn(real_rows, DIM, generator=g, device="cuda").bfloat16()
    ids = torch.full((padded_rows, TOPK), EXPERTS, dtype=torch.int32, device="cuda")
    scores = torch.rand(real_rows, EXPERTS, generator=g, device="cuda")
    rows = torch.arange(real_rows, device="cuda")
    scores[rows, START + rows % LOCAL] += 2  # every row has a local expert; ids stay distinct per row
    ids[:real_rows] = scores.topk(TOPK, -1).indices.int()
    weights = torch.rand(padded_rows, TOPK, generator=g, device="cuda")
    return hidden, ids, weights


def _run_one(experts, gemm, config, hidden, ids):
    """One GEMM of the layer with `config` as its whole tuning list; returns its output rows for local routes."""
    from humming.forward import humming_forward
    from humming.kernel.humming import HummingKernel

    from resin_models_cuda.deepseek_v41.vllm_moe import moe_align_block_size

    plan = experts.plan(ids)
    x_q, x_s, gate_up = experts.gate_up(hidden, plan)
    act, act_s = experts.activate(gate_up, plan)
    tuning = json.dumps([[0, UNBOUNDED, config]])
    layer = experts.w13_config if gemm == "w13" else experts.w2_config
    HummingKernel.prepare_kernels(layer.to_str(), experts.compute_config, tuning, hidden.device)
    align = moe_align_block_size(plan.topk_ids, config["block_shape"][0], EXPERTS, experts.expert_map, LOCAL)
    rows = ids.shape[0] * TOPK
    if gemm == "w13":
        out = torch.empty(rows, 2 * INTER, dtype=torch.bfloat16, device="cuda")
        args = dict(inputs=x_q, weight=experts.w13_weight, weight_scale=experts.w13_scale,
                    weight_scale_2=experts.w13_scale_2, input_scale=x_s, top_k=TOPK)
    else:
        out = torch.empty(rows, DIM, dtype=torch.bfloat16, device="cuda")
        args = dict(inputs=act, weight=experts.w2_weight, weight_scale=experts.w2_scale,
                    weight_scale_2=experts.w2_scale_2, input_scale=act_s, top_k=1)
    humming_forward(layer, outputs=out, locks=experts.locks, sorted_ids=align[0], expert_ids=align[1],
                    num_tokens_padded=align[2], valid_shape_m=plan.valid_shape_m,
                    compute_config=experts.compute_config, tuning_config=tuning, **args)
    flat = ids.flatten().long()
    local = ((flat >= START) & (flat < START + LOCAL)).nonzero().flatten()
    return out[local].float(), local, (x_q, x_s, act, act_s)


def _reference(gemm, weights, local, ids, inputs):
    w13, s13, w2, s2 = weights
    x_q, x_s, act, act_s = inputs
    experts = ids.flatten().long()[local] - START
    if gemm == "w13":  # vLLM order [gate | up]; the checkpoint buffer is [up | gate]
        w = torch.cat((w13[:, INTER:], w13[:, :INTER]), 1)
        s = torch.cat((s13[:, INTER:], s13[:, :INTER]), 1)
        x, rows = _dequant_fp8(x_q, x_s), local // TOPK
    else:
        w, s, x, rows = w2, s2, _dequant_fp8(act, act_s), local
    out = torch.empty(local.numel(), w.shape[1], device="cuda")
    for e in torch.unique(experts).tolist():
        sel = (experts == e).nonzero().flatten()
        out[sel] = x[rows[sel]] @ _dequant_fp4(w[e], s[e]).T
    return out


@pytest.mark.parametrize("real_rows", [3, 40, 700])
@pytest.mark.parametrize("gemm", ["w13", "w2"])
def test_every_heuristic_config_matches_the_reference_and_its_reduction_class(weights, monkeypatch, gemm,
                                                                               real_rows):
    experts = _experts(weights, monkeypatch)
    hidden, ids, _ = _receive(real_rows, real_rows)
    tuning = experts.w13_tuning if gemm == "w13" else experts.w2_tuning
    configs = {json.dumps(c, sort_keys=True, default=str): c for _, _, c in tuning}.values()
    m = math.ceil(real_rows * TOPK * LOCAL / EXPERTS)
    chosen = next(c for lo, hi, c in tuning if lo < m <= hi)
    base, local, inputs = _run_one(experts, gemm, chosen, hidden, ids)
    ref = _reference(gemm, weights, local, ids, inputs)
    other_class = []
    for config in configs:
        got, _, _ = _run_one(experts, gemm, config, hidden, ids)
        rel = float((got - ref).norm() / ref.norm())
        assert rel < 1e-2, (config, rel)
        if moe_tuning.reduction_class(config) == moe_tuning.reduction_class(chosen):
            assert torch.equal(got, base), config
        else:
            other_class.append((config["block_shape"], float((got - base).abs().max())))
    print(f"{gemm} rows={real_rows}: configs in another reduction class (block, max |diff|): {other_class}")


def test_layer_output_is_the_same_with_padded_or_routed_tile_choice(weights, monkeypatch):
    hidden, ids, w = _receive(5, 64)  # decode-like: 5 real rows in a 64-row padded buffer
    padded = _experts(weights, monkeypatch, "padded")
    routed = _experts(weights, monkeypatch, "routed")
    p_plan, r_plan = padded.plan(ids), routed.plan(ids)
    assert r_plan.valid_shape_m < p_plan.valid_shape_m
    pick = lambda e, m: next(c for lo, hi, c in e.w13_tuning if lo < m <= hi)  # noqa: E731
    p_cfg, r_cfg = pick(padded, p_plan.valid_shape_m), pick(routed, r_plan.valid_shape_m)
    a, b = padded(hidden, ids, w), routed(hidden, ids, w)
    if moe_tuning.reduction_class(p_cfg) == moe_tuning.reduction_class(r_cfg):
        assert torch.equal(a, b)
    else:
        assert float((a - b).norm() / a.norm()) < 1e-2
        pytest.skip(f"the two picks differ in reduction class ({p_cfg['block_shape']} vs {r_cfg['block_shape']}): "
                    "close, not asserted identical")


def test_layer_output_is_the_same_with_a_same_class_table_entry(weights, monkeypatch, tmp_path):
    from resin_models_cuda.deepseek_v41.vllm_moe import humming_version

    hidden, ids, w = _receive(40, 40)
    plain = _experts(weights, monkeypatch)
    m = plain.plan(ids).valid_shape_m
    chosen = next(c for lo, hi, c in plain.w13_tuning if lo < m <= hi)
    swap = next((c for _, _, c in plain.w13_tuning
                 if c is not chosen and moe_tuning.reduction_class(c) == moe_tuning.reduction_class(chosen)), None)
    if swap is None:
        pytest.skip("Humming's list has no other config in the same reduction class at this shape")
    table = tmp_path / "table.json"
    entry = {"gemm": "w13", "layer": plain.w13_config.to_str(), "batch_invariant": True, "lower": m - 1,
             "upper": m, "config": swap, "us": 1.0, "heuristic_us": 2.0, "finding": "test"}
    table.write_text(json.dumps({"schema": 1, "device": torch.cuda.get_device_name(), "humming": humming_version(),
                                 "entries": [entry]}, default=str))
    moe_tuning._load_once.cache_clear()
    tuned = _experts(weights, monkeypatch, table=str(table))
    assert tuned.tuning_applied.entries == [("w13", m - 1, m, "test")]
    assert torch.equal(plain(hidden, ids, w), tuned(hidden, ids, w))
