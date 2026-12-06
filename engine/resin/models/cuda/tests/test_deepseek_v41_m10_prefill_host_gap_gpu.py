"""Neon M10 Tier-1 Oracle (1x H200): prefill host gap of the fused HC transition (RESIN_M_HC_HOST_FAST).

CUPTI (neon-tp4-v8, `prefill 4096 tok @32k`): wall 149.3 ms, summed kernel time 102.8 ms, host gap 46.5 ms. The gap
is the same at 32k and 98k (46.5 / 46.1 ms), so it is a fixed per-chunk cost, not O(context) host work, and it moves
with the deployment's host CPU (v2 37.1, v7 24.5, v8 46.5 ms at a stable ~103-110 ms of GPU time): the eager part of
the prefill step is CPU-dispatch-bound. No per-layer host sync exists on that path (overflow flags, native rows,
padded MoE tile rows, Engram prefetch and the tensor-graph replays are all sync-free), so every host microsecond
spent dispatching it is a wall microsecond.

`lane_m.hc_transition` is the most-called eager op of the prefill step (RESIN_STACK_PREFILL_HC=1: 81 calls per chunk,
2 per layer + 1). On the large-row path its GPU time is ~116 us per call (_hc_expand_collapse_large 4.58 ms +
DeepGEMM tf32_hc_prenorm 2.86 ms + _hc_transition_b 1.96 ms over 81 calls), while each call re-reads ~14 RESIN_M_HC_*
variables (int-parsed), RESIN_M_HC_PDL once per launch and makes 8 allocator calls before its 3 launches.
RESIN_M_HC_HOST_FAST=1 resolves the knobs once per process and carves the 6 FP32 tensors from 2 allocations: the same
kernels with the same arguments, so outputs must be bit-identical.

Records (all [FORGE_ORACLE]):
  * m10_hc_host_dispatch_r{rows}: host-side dispatch microseconds per call, measured while the GPU is held busy by
    torch.cuda._sleep (no back-pressure), baseline vs candidate. This is the quantity the flag reduces.
  * m10_hc_prefill_chain_r{rows}: synchronized eager wall of an 81-call prefill chain (one 4096-token chunk's HC
    transitions) baseline vs candidate, with the chain's CUDA-graph replay time as the pure-GPU floor; host_gap_us =
    wall - graph floor. Bit-exactness against the baseline chain, graph == eager and replay self-equality checked.
"""
from __future__ import annotations

import json
import os
import statistics
import time

import pytest
import torch

CHAIN_CALLS = 81  # 2 HC transitions per layer x 40 + 1 (CUPTI: 81 _hc_transition_b per prefill chunk)
DIM, HC, NMIX = 5120, 4, 24  # DeepSeek-V4.1-Flash hidden width, hc_mult, (2 + hc) * hc mixes

# neon-tp4-v8's HC environment (runs/neon-dsv41/neon-tp4-v8-profile-1205-023156.json overrides.env)
_V8_HC_ENV = {
    "RESIN_M_HC_TF32": "1",
    "RESIN_M_HC_LARGE": "1",
    "RESIN_M_HC_LARGE_MIN_ROWS": "64",
    "RESIN_M_HC_BLOCK_B": "1024",
    "RESIN_M_HC_B_WARPS": "4",
    "RESIN_M_HC_FUSED": "0",
    "RESIN_M_PDL": "1",
}


def _emit_oracle(payload: dict) -> None:
    line = json.dumps(payload)
    print(f"[FORGE_ORACLE] {line}", flush=True)
    rep = os.environ.get("ARC_OPTEST_REPORT")
    if rep:
        with open(rep, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _set_env(monkeypatch, *, fast: bool) -> None:
    from resin_models_cuda.deepseek_v41 import lane_m

    for key, value in _V8_HC_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("RESIN_M_HC_HOST_FAST", "1" if fast else "0")
    lane_m.flag.cache_clear()
    lane_m._cached_hc_knobs.cache_clear()


def _inputs(rows: int, device):
    g = torch.Generator(device=device).manual_seed(1010)
    fn = torch.randn(NMIX, HC * DIM, dtype=torch.float32, device=device, generator=g) * 0.02
    scale = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device)
    base = torch.randn(NMIX, dtype=torch.float32, device=device, generator=g) * 0.05
    norm_weight = torch.ones(DIM, dtype=torch.bfloat16, device=device)
    output = (torch.randn(rows, DIM, dtype=torch.float32, device=device, generator=g) * 0.3).to(torch.bfloat16)
    residual = (torch.randn(rows, HC, DIM, dtype=torch.float32, device=device, generator=g) * 0.3).to(torch.bfloat16)
    post = torch.full((rows, HC), 0.5, dtype=torch.float32, device=device)
    comb = torch.eye(HC, dtype=torch.float32, device=device).expand(rows, HC, HC).contiguous()
    pre = torch.full((rows, HC), 0.25, dtype=torch.float32, device=device)
    return (fn, scale, base, norm_weight), output, (residual, post, comb, pre)


def _chain(weights, output, state, calls: int = CHAIN_CALLS):
    """One prefill chunk's HC transitions: each consumes the previous transition's residual, post, comb and pre."""
    from resin_models_cuda.deepseek_v41 import lane_m

    fn, scale, base, norm_weight = weights
    residual, post, comb, pre = state
    value = None
    for _ in range(calls):
        value, residual, pre, post, comb = lane_m.hc_transition(
            output, residual, post, comb, pre, fn, scale, base, norm_weight,
            norm_eps=1e-6, hc_eps=1e-6, iters=20, quant=False,
        )
    return value, residual, pre, post, comb


def _host_us_per_call(weights, output, state, *, reps: int = 7, calls: int = 40) -> float:
    """Median host dispatch us per hc_transition, the GPU held busy so launches never wait on the device."""
    _chain(weights, output, state, calls=4)  # warm (JIT, allocator blocks)
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        torch.cuda._sleep(200_000_000)  # ~100 ms of GPU spin: the issue loop below never back-pressures
        t0 = time.perf_counter()
        _chain(weights, output, state, calls=calls)
        samples.append((time.perf_counter() - t0) * 1e6 / calls)
        torch.cuda.synchronize()
    return statistics.median(samples)


def _wall_us(weights, output, state, *, reps: int = 7) -> tuple[float, tuple]:
    """Median synchronized eager wall (us) of one CHAIN_CALLS chain and its outputs."""
    out = _chain(weights, output, state)
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = _chain(weights, output, state)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(samples), out


def _graph_us(weights, output, state, *, replays: int = 10):
    """The chain captured once: pure-GPU floor (us per chain), and two replays' outputs (cloned)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _chain(weights, output, state, calls=2)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        g_out = _chain(weights, output, state)
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    r1 = tuple(t.clone() for t in g_out)
    graph.replay()
    torch.cuda.synchronize()
    r2 = tuple(t.clone() for t in g_out)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    us = start.elapsed_time(end) * 1000.0 / replays
    del graph
    return us, r1, r2


def _max_abs(a: tuple, b: tuple) -> float:
    return max(float((x.float() - y.float()).abs().max().item()) for x, y in zip(a, b, strict=True))


def _equal(a: tuple, b: tuple) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9, reason="needs CUDA sm90 (H200)"
)
def test_m10_prefill_hc_host_fast_oracle(monkeypatch):
    """RESIN_M_HC_HOST_FAST: host dispatch per HC transition and the 81-call prefill chain's wall/host gap, 0 ULP."""
    pytest.importorskip("deep_gemm")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    with torch.inference_mode():
        for rows in (4096, 1024):
            weights, output, state = _inputs(rows, device)

            _set_env(monkeypatch, fast=False)
            base_host = _host_us_per_call(weights, output, state)
            base_wall, base_out = _wall_us(weights, output, state)
            floor_us, _, _ = _graph_us(weights, output, state)

            _set_env(monkeypatch, fast=True)
            cand_host = _host_us_per_call(weights, output, state)
            cand_wall, cand_out = _wall_us(weights, output, state)
            cand_floor, r1, r2 = _graph_us(weights, output, state)

            diff = _max_abs(cand_out, base_out)
            exact = _equal(cand_out, base_out)
            graph_eq = _equal(r1, cand_out)
            replay_eq = _equal(r1, r2)
            common = {
                "op_family": "prefill_host_gap",
                "max_abs_diff": round(diff, 6),
                "rel_l2_diff": 0.0 if exact else round(float(
                    (cand_out[1].float() - base_out[1].float()).norm().item()
                    / max(base_out[1].float().norm().item(), 1e-6)), 8),
                "bit_exact": exact,
                "graph_eq": graph_eq,
                "replay_self_eq": replay_eq,
                "require_bit_exact": True,
                "tol_abs": 0.0,
                "tol_rel": 0.0,
            }
            _emit_oracle({
                "name": f"m10_hc_host_dispatch_r{rows}",
                "baseline_us": round(base_host, 2),
                "candidate_us": round(cand_host, 2),
                **common,
                "notes": (
                    f"HOST_US per hc_transition (GPU held busy, no back-pressure) rows={rows}: "
                    f"{base_host:.1f} -> {cand_host:.1f} us; x{CHAIN_CALLS}/chunk saves "
                    f"{(base_host - cand_host) * CHAIN_CALLS / 1000:.2f} ms of CPU-bound prefill dispatch"
                ),
            })
            _emit_oracle({
                "name": f"m10_hc_prefill_chain_r{rows}",
                "baseline_us": round(base_wall, 2),
                "candidate_us": round(cand_wall, 2),
                "gpu_graph_floor_us": round(floor_us, 2),
                "baseline_host_gap_us": round(max(0.0, base_wall - floor_us), 2),
                "candidate_host_gap_us": round(max(0.0, cand_wall - cand_floor), 2),
                **common,
                "notes": (
                    f"SYNC_WALL_US {CHAIN_CALLS}-call eager HC chain rows={rows}: {base_wall:.0f} -> {cand_wall:.0f} us "
                    f"(graph floor {floor_us:.0f}/{cand_floor:.0f} us; host gap "
                    f"{max(0.0, base_wall - floor_us):.0f} -> {max(0.0, cand_wall - cand_floor):.0f} us); "
                    f"bit_exact={exact} graph_eq={graph_eq} replay_eq={replay_eq}"
                ),
            })
            assert exact, f"RESIN_M_HC_HOST_FAST changed HC outputs at rows={rows} (max_abs={diff})"
            assert graph_eq and replay_eq, f"HC chain graph replay differs from eager at rows={rows}"
            del weights, output, state, base_out, cand_out, r1, r2
            torch.cuda.empty_cache()
