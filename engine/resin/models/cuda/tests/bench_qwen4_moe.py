"""Check and time Qwen4's fused routed-expert epilogues on one GPU (no engine build).

``fused_experts_fp8`` (w13 GEMM with SwiGLU + BF16 round + FP8 group quant in its
epilogue, one combine kernel for the routed sum and the gated shared expert) against
``unfused_experts_fp8`` (the stand-in's separate ops) at the model's shapes (hidden
2048, I 512, top-8, block-128 FP8):
- the FP8 activations and their scales must be equal bit for bit;
- the layer output must be within one BF16 rounding (the routed sum's FP32 order is
  the kernel's slot order; torch's ``sum(1)`` may associate differently).
The fused path's captured-graph replay must equal eager bit for bit on new inputs
(``graph_check``). Then both paths are captured in a CUDA graph and timed at decode
batches 1, 8, 16.

    python tests/bench_qwen4_moe.py --out results/moe.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

_PATH = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4" / "moe.py"
_SPEC = importlib.util.spec_from_file_location("qwen4_moe_bench", _PATH)
moe = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = moe
_SPEC.loader.exec_module(moe)
_GRAPH_SPEC = importlib.util.spec_from_file_location(
    "qwen4_graph_check_moe", Path(__file__).resolve().parent / "qwen4_graph_check.py"
)
_graph = importlib.util.module_from_spec(_GRAPH_SPEC)
_GRAPH_SPEC.loader.exec_module(_graph)

HIDDEN, INTER, TOP_K = 2048, 512, 8


def problem(tokens: int, experts: int, seed: int) -> tuple:
    generator = torch.Generator().manual_seed(seed)

    def fp8(*shape):
        return (torch.randn(shape, generator=generator) * 0.6).to(torch.float8_e4m3fn).cuda()

    def scales(*shape):
        return (torch.rand(shape, generator=generator) * 0.02 + 0.002).cuda()

    w13 = fp8(experts, 2 * INTER, HIDDEN)
    w13_scale = scales(experts, 2 * INTER // 128, HIDDEN // 128)
    w2 = fp8(experts, HIDDEN, INTER)
    w2_scale = scales(experts, HIDDEN // 128, INTER // 128)
    hidden = torch.randn(tokens, HIDDEN, generator=generator).bfloat16().cuda()
    logits = torch.randn(tokens, experts, generator=generator).cuda()
    weights, ids = torch.topk(torch.softmax(logits, -1), TOP_K, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True)
    shared = torch.randn(tokens, HIDDEN, generator=generator).bfloat16().cuda()
    gate = torch.randn(tokens, 1, generator=generator).bfloat16().cuda()
    return hidden, w13, w13_scale, w2, w2_scale, weights, ids, shared, gate


def activations(args: tuple, fused: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 SwiGLU activations and scales of the w13 stage, fused or as the op chain."""
    hidden, w13, w13_scale, _, _, _, ids, _, _ = args
    routes = ids.shape[0] * TOP_K
    tile = moe._tile(routes)
    sorted_ids, expert_ids, padded = moe.align_routes(ids, w13.shape[0], tile["BLOCK_SIZE_M"])
    qa, qa_scale = moe.per_token_group_quant_fp8(hidden)
    if fused:
        return moe._grouped_gemm_swiglu_quant(
            qa, qa_scale, w13, w13_scale, sorted_ids, expert_ids, padded, routes, TOP_K, tile
        )
    gate_up = moe._grouped_gemm(
        qa, qa_scale, w13, w13_scale, sorted_ids, expert_ids, padded, routes, TOP_K, tile, None
    )
    gate, up = gate_up.float().split(INTER, dim=-1)
    activated = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
    return moe.per_token_group_quant_fp8(activated)


def check(tokens: int, experts: int = 64, seed: int = 0) -> dict:
    args = problem(tokens, experts, seed)
    q_fused, s_fused = activations(args, fused=True)
    q_chain, s_chain = activations(args, fused=False)
    q_mismatch = int((q_fused.view(torch.uint8) != q_chain.view(torch.uint8)).sum())
    got = moe.fused_experts_fp8(*args)
    want = moe.unfused_experts_fp8(*args)
    diff = (got.float() - want.float()).abs()
    ulp = want.float().abs().clamp_min(2.0**-126) * 2.0**-7  # one BF16 ulp, upper bound
    return {
        "tokens": tokens,
        "routes": tokens * TOP_K,
        "q_bytes_mismatch": q_mismatch,
        "scales_mismatch": int((s_fused != s_chain).sum()),
        "out_equal_frac": float((diff == 0).float().mean()),
        "out_max_abs_diff": float(diff.max()),
        "out_over_one_ulp": int((diff > ulp).sum()),
        "out_finite": bool(torch.isfinite(got.float()).all()),
    }


def combine_parts(tokens: int, seed: int = 2) -> dict:
    """Mismatch fraction of ``combine_routes`` against torch per part: the routed sum
    alone (shared output zero) and the gated shared expert alone (down rows zero)."""
    generator = torch.Generator().manual_seed(seed)
    down = torch.randn(tokens * TOP_K, HIDDEN, generator=generator).bfloat16().cuda()
    shared = torch.randn(tokens, HIDDEN, generator=generator).bfloat16().cuda()
    gate = torch.randn(tokens, 1, generator=generator).bfloat16().cuda()
    cases = {
        "sum_only": (down, torch.zeros_like(shared)),
        "shared_only": (torch.zeros_like(down), shared),
        "both": (down, shared),
    }
    report: dict = {"tokens": tokens}
    for name, (d, s) in cases.items():
        got = moe.combine_routes(d, TOP_K, s, gate)
        want = moe.combine_routes_reference(d, TOP_K, s, gate)
        report[name] = float((got != want).float().mean())
    kernel_gate = moe.combine_routes(
        torch.zeros_like(down), TOP_K, torch.ones_like(shared), gate
    )[:, 0]
    report["sigmoid_mismatch"] = float((kernel_gate != torch.sigmoid(gate)[:, 0]).float().mean())
    return report


def passed(result: dict) -> bool:
    return (
        result["q_bytes_mismatch"] == 0
        and result["scales_mismatch"] == 0
        and result["out_finite"]
        and result["out_over_one_ulp"] == 0
    )


def graph_check(tokens: int, experts: int = 64) -> dict:
    """``fused_experts_fp8`` (w13 SwiGLU/quant epilogue, w2, combine) captured in a CUDA
    graph, replayed on new token inputs and routes, against eager bit for bit."""
    hidden, w13, w13_scale, w2, w2_scale, *routing = problem(tokens, experts, seed=0)
    new = problem(tokens, experts, seed=1)
    new_hidden, new_routing = new[0], new[5:]

    # Expert weights stay; hidden, routing weights and ids, shared output and gate change.
    def run(x, topk_weights, topk_ids, shared, gate):
        return moe.fused_experts_fp8(x, w13, w13_scale, w2, w2_scale, topk_weights, topk_ids, shared, gate)

    return {
        "tokens": tokens,
        "graph_equals_eager": _graph.graph_matches_eager(
            run, (hidden, *routing), (new_hidden, *new_routing)
        ),
    }


def graph_us(fn, replays: int = 200) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / replays


def bench(tokens: int, experts: int = 256) -> dict:
    args = problem(tokens, experts, seed=1)
    return {
        "tokens": tokens,
        "experts": experts,
        "fused_us": graph_us(lambda: moe.fused_experts_fp8(*args)),
        "chain_us": graph_us(lambda: moe.unfused_experts_fp8(*args)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/moe.json")
    parser.add_argument("--checks-only", action="store_true", help="skip the timing")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import triton

    report: dict = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
    }
    report["combine_parts"] = [combine_parts(tokens) for tokens in (1, 16, 256)]
    report["checks"] = [check(tokens) for tokens in (1, 8, 16, 200, 1024)]
    report["graph"] = [graph_check(tokens) for tokens in (1, 16, 200)]
    if not args.checks_only:
        report["bench"] = [bench(tokens) for tokens in (1, 8, 16)]
    report["pass"] = all(passed(c) for c in report["checks"]) and all(
        g["graph_equals_eager"] for g in report["graph"]
    )
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
