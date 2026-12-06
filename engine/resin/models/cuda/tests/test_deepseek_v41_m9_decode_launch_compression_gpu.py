"""Neon M9 Tier-1 Oracle (1x H200): decode launch compression, CUDA-graph replay timing.

CUPTI (neon-tp4-v8 profile, steady decode at 100k context, draft_tokens=5): b=16 runs 1526 kernels per step (19.62 ms),
b=1 1391 (9.15 ms); host_gap_ms = 0 (graph replay), so a launch costs its own runtime plus the dependent-launch bubble
in front of the next kernel. Two of the three targeted kernel families are pure data movement that a neighbouring
kernel can do while it already holds the data:

  * `at::native::elementwise_kernel<128, 4, ...direct_copy...>`: 42.8 launches / 119 us per b=16 step. Source:
    sm90/k3_fp8_gemm.Fp8Block32Gemm._dequant_path, the grouped O-A (wo_a, G = 2 local groups x 1024 x 4096 at TP4,
    8.4M <= 10M so its BF16 weights are cached) above 64 rows under RESIN_M_FP8_GROUPED_BMM=1:
        bmm_out = torch.bmm(values, weight^T)      # [G, M, N] contiguous
        out.copy_(bmm_out.transpose(0, 1))         # strided [G, M, N] -> [M, G, N]: the elementwise_kernel
    cuBLAS strided-batched GEMM takes any ldc / strideC, so with RESIN_M_BMM_STRIDED_OUT=1 the GEMM writes [M, G, N]
    directly through out.transpose(0, 1) (ldc = G * N, batch stride N): one launch, same tile math.
  * `_per_token_group_quant_fp8_ue8m0`: 40.9 launches per step at every batch size (1.75 us + bubble). Source:
    vllm_moe.VllmHummingExperts.gate_up -> per_token_group_quant_fp8(hidden), where hidden is the FFN-side HC
    transition's output (RMSNorm(collapse) * weight, already in registers of the fused HC kernel / kernel B). With
    RESIN_M_HC_QUANT128=1 that kernel also writes vLLM's 128-group UE8M0 cast (the same expressions), attached to the
    value; per_token_group_quant_fp8 returns it instead of launching.

Records (all [FORGE_ORACLE], require_bit_exact): CUDA-graph replay of an 8-layer chain, baseline flag off vs on.
  * m9_hc_quant128_chain_r{rows}: rows 6 (b=1 verify: tiled kernel A + kernel B), 96 (b=16 verify: single-launch
    fused HC) and 192 (b=32: above the default RESIN_M_HC_QUANT128_MAX_ROWS=128, so a no-op guard). Each layer: FFN
    HC transition + MoE input cast. Value, residual, pre/post/comb and the FP8 codes and scales compared byte for
    byte.
  * m9_grouped_bmm_strided_out_r{rows}: rows 72, 96, 192 of the wo_a shape; outputs compared byte for byte.
"""
from __future__ import annotations

import json
import os

import pytest
import torch

LAYERS = 8  # decode layers per captured graph (amortizes the graph launch over a realistic dependent chain)
DIM, HC, NMIX = 5120, 4, 24  # DeepSeek-V4.1-Flash hidden width, hc_mult, (2 + hc) * hc mixes
WO_A_GROUPS, WO_A_N, WO_A_K = 2, 1024, 4096  # TP4 local O-A groups (8 / 4), o_lora_rank, 64 heads x 512 / 8 groups

# neon-tp4-v9's HC / dense-FP8 environment (infra/launcher/deepseek_v41.json settings.neon-tp4-v9.env)
_V9_ENV = {
    "RESIN_M_HC_TF32": "1",
    "RESIN_M_HC_LARGE": "1",
    "RESIN_M_HC_LARGE_MIN_ROWS": "64",
    "RESIN_M_HC_BLOCK_B": "1024",
    "RESIN_M_HC_B_WARPS": "4",
    "RESIN_M_HC_FUSED": "1",
    "RESIN_M_HC_HOST_FAST": "1",
    "RESIN_M_HC_LAZY_FN": "1",
    "RESIN_M_PDL": "1",
    "RESIN_M_FP8_HUMMING": "1",
    "RESIN_M_FP8_MANY_ROWS": "0",
    "RESIN_M_FP8_CACHE_SMALL_BF16": "1",
    "RESIN_M_FP8_SKIP_FAKE_QUANT": "1",
    "RESIN_M_FP8_CUBLAS_MM": "1",
    "RESIN_M_FP8_GROUPED_BMM": "1",
}


def _emit_oracle(payload: dict) -> None:
    line = json.dumps(payload)
    print(f"[FORGE_ORACLE] {line}", flush=True)
    rep = os.environ.get("ARC_OPTEST_REPORT")
    if rep:
        with open(rep, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _set_env(monkeypatch, **flags: bool) -> None:
    from resin_models_cuda.deepseek_v41 import lane_m

    for key, value in _V9_ENV.items():
        monkeypatch.setenv(key, value)
    for key, on in flags.items():
        monkeypatch.setenv(key, "1" if on else "0")
    lane_m.flag.cache_clear()
    lane_m._cached_hc_knobs.cache_clear()


def _bench_graph_us(fn, *, warmup: int = 4, replays: int = 60):
    """Capture fn in a CUDA graph -> (us per replay, eager outputs, replay 1 outputs, replay 2 outputs)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            out_eager = fn()
    torch.cuda.synchronize()
    out_eager = tuple(t.clone() for t in out_eager)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg, stream=s):
        g_out = fn()
    torch.cuda.synchronize()
    cg.replay()
    torch.cuda.synchronize()
    r1 = tuple(t.clone() for t in g_out)
    cg.replay()
    torch.cuda.synchronize()
    r2 = tuple(t.clone() for t in g_out)
    for _ in range(8):
        cg.replay()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(replays):
        cg.replay()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / replays, out_eager, r1, r2


def _kernels_per_call(fn) -> int:
    """CUDA kernels one eager call of fn launches (torch.profiler), or -1 when the profiler is unavailable."""
    try:
        from torch.profiler import ProfilerActivity, profile

        fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    except Exception:  # noqa: BLE001
        return -1


def _same(a: tuple, b: tuple) -> bool:
    return all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(a, b, strict=True))


def _max_abs(a: tuple, b: tuple) -> float:
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        if x.dtype == torch.uint8:  # FP8 bytes: count differing bytes as 1.0
            worst = max(worst, float((x != y).any()))
        else:
            worst = max(worst, float((x.float() - y.float()).abs().max()))
    return worst


# ----------------------------------------------------------------------------------------------------------------
# 1. RESIN_M_HC_QUANT128: FFN HC transition + MoE input cast, one launch instead of two per layer.


def _hc_inputs(rows: int, device):
    g = torch.Generator(device=device).manual_seed(909)
    fn = torch.randn(NMIX, HC * DIM, dtype=torch.float32, device=device, generator=g) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    base = torch.randn(NMIX, dtype=torch.float32, device=device, generator=g) * 0.05
    norm_weight = (1.0 + 0.2 * torch.randn(DIM, dtype=torch.float32, device=device, generator=g)).to(torch.bfloat16)
    output = (torch.randn(rows, DIM, dtype=torch.float32, device=device, generator=g) * 0.3).to(torch.bfloat16)
    residual = (torch.randn(rows, HC, DIM, dtype=torch.float32, device=device, generator=g) * 0.3).to(torch.bfloat16)
    post = 2.0 * torch.sigmoid(torch.randn(rows, HC, dtype=torch.float32, device=device, generator=g))
    comb = torch.softmax(torch.randn(rows, HC, HC, dtype=torch.float32, device=device, generator=g), dim=-1)
    pre = torch.sigmoid(torch.randn(rows, HC, dtype=torch.float32, device=device, generator=g)) + 1e-6
    return (fn, scale, base, norm_weight), output, (residual, post, comb, pre)


def _hc_chain(weights, output, state, *, quant128: bool):
    """LAYERS FFN-side HC transitions, each followed by the routed experts' input cast (vllm_moe gate_up step 1)."""
    from resin_models_cuda.deepseek_v41 import lane_m
    from resin_models_cuda.deepseek_v41.vllm_moe import per_token_group_quant_fp8

    fn, scale, base, norm_weight = weights
    residual, post, comb, pre = state
    outs = []
    for _ in range(LAYERS):
        value, residual, pre, post, comb = lane_m.hc_transition(
            output, residual, post, comb, pre, fn, scale, base, norm_weight,
            norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=False, quant128=quant128,
        )
        x_q, x_s = per_token_group_quant_fp8(value.to(torch.bfloat16).contiguous())
        outs += [x_q.view(torch.uint8), x_s]
    return (value, residual, pre, post, comb, *outs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA H200")
@pytest.mark.parametrize("rows", [6, 96, 192])
def test_m9_hc_quant128_chain_graph(monkeypatch, rows):
    device = torch.device("cuda")
    weights, output, state = _hc_inputs(rows, device)

    _set_env(monkeypatch, RESIN_M_HC_QUANT128=False)
    base_us, base_eager, b1, b2 = _bench_graph_us(lambda: _hc_chain(weights, output, state, quant128=False))
    base_k = _kernels_per_call(lambda: _hc_chain(weights, output, state, quant128=False))

    _set_env(monkeypatch, RESIN_M_HC_QUANT128=True)
    from resin_models_cuda.deepseek_v41 import lane_m

    applied = rows <= lane_m.hc_knobs(DIM).quant128_max  # RESIN_M_HC_QUANT128_MAX_ROWS (default 128)
    cand_us, cand_eager, c1, c2 = _bench_graph_us(lambda: _hc_chain(weights, output, state, quant128=True))
    cand_k = _kernels_per_call(lambda: _hc_chain(weights, output, state, quant128=True))

    bit_exact = _same(b1, c1) and _same(base_eager, cand_eager)
    graph_eq = _same(c1, cand_eager)
    replay_eq = _same(c1, c2) and _same(b1, b2)
    _emit_oracle({
        "name": f"m9_hc_quant128_chain_r{rows}",
        "op_family": "hc_transition+per_token_group_quant_fp8",
        "baseline_us": round(base_us, 3),
        "candidate_us": round(cand_us, 3),
        "bytes_moved": LAYERS * rows * DIM * (2 + 1 + 2 * 4 + 2) + LAYERS * rows * (DIM // 128) * 4,
        "max_abs_diff": 0.0 if bit_exact else _max_abs(b1, c1),
        "bit_exact": bit_exact,
        "graph_eq": graph_eq,
        "replay_self_eq": replay_eq,
        "require_bit_exact": True,
        "notes": (f"flag RESIN_M_HC_QUANT128; {LAYERS}-layer graph chain; kernels/chain {base_k} -> {cand_k}; "
                  f"path {'fused HC' if 32 <= rows <= 256 else 'HC A + B'}; cast fused: {applied}"),
    })
    assert bit_exact and graph_eq and replay_eq
    if base_k > 0 and cand_k > 0:
        assert cand_k == base_k - (LAYERS if applied else 0)


# ----------------------------------------------------------------------------------------------------------------
# 2. RESIN_M_BMM_STRIDED_OUT: grouped O-A (wo_a) above 64 rows writes [M, G, N] from cuBLAS directly.


def _wo_a_gemm(device):
    from resin_models_cuda.deepseek_v41.sm90.k3_fp8_gemm import Fp8Block32Gemm

    g = torch.Generator(device=device).manual_seed(919)
    w = (torch.randn(WO_A_GROUPS, WO_A_N, WO_A_K, dtype=torch.float32, device=device, generator=g) * 64.0)
    weight = w.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    exps = torch.randint(118, 124, (WO_A_GROUPS, WO_A_N // 32, WO_A_K // 32), device=device, generator=g)
    gemm = Fp8Block32Gemm(weight, exps.to(torch.uint8))
    assert gemm.weight_bf16 is not None, "RESIN_M_FP8_CACHE_SMALL_BF16 must cache wo_a's BF16 weights"
    return gemm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA H200")
@pytest.mark.parametrize("rows", [72, 96, 192])
def test_m9_grouped_bmm_strided_out_graph(monkeypatch, rows):
    device = torch.device("cuda")
    _set_env(monkeypatch, RESIN_M_BMM_STRIDED_OUT=False)
    gemm = _wo_a_gemm(device)
    g = torch.Generator(device=device).manual_seed(rows)
    xs = [(torch.randn(rows, WO_A_GROUPS, WO_A_K, dtype=torch.float32, device=device, generator=g) * 0.5)
          .to(torch.bfloat16) for _ in range(LAYERS)]

    def chain():
        return tuple(gemm(x) for x in xs)

    base_us, base_eager, b1, b2 = _bench_graph_us(chain)
    base_k = _kernels_per_call(chain)

    _set_env(monkeypatch, RESIN_M_BMM_STRIDED_OUT=True)
    cand_us, cand_eager, c1, c2 = _bench_graph_us(chain)
    cand_k = _kernels_per_call(chain)

    bit_exact = _same(b1, c1) and _same(base_eager, cand_eager)
    graph_eq = _same(c1, cand_eager)
    replay_eq = _same(c1, c2) and _same(b1, b2)
    _emit_oracle({
        "name": f"m9_grouped_bmm_strided_out_r{rows}",
        "op_family": "fp8_block32_grouped_dequant_bmm",
        "baseline_us": round(base_us, 3),
        "candidate_us": round(cand_us, 3),
        "bytes_moved": LAYERS * (WO_A_GROUPS * WO_A_N * WO_A_K * 2 + rows * WO_A_GROUPS * (WO_A_K + WO_A_N) * 2),
        "flops": LAYERS * 2 * rows * WO_A_GROUPS * WO_A_N * WO_A_K,
        "max_abs_diff": 0.0 if bit_exact else _max_abs(b1, c1),
        "bit_exact": bit_exact,
        "graph_eq": graph_eq,
        "replay_self_eq": replay_eq,
        "require_bit_exact": True,
        "notes": f"flag RESIN_M_BMM_STRIDED_OUT; {LAYERS} wo_a calls per graph; kernels/chain {base_k} -> {cand_k}",
    })
    assert bit_exact and graph_eq and replay_eq
    if base_k > 0 and cand_k > 0:
        assert cand_k <= base_k - LAYERS
