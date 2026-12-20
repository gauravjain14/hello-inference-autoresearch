"""Check and time Qwen4's fused per-head norms on one GPU (no engine build).

Against transcriptions of the reference ops (``Qwen4ExpTextRMSNormGated``; one-centered
RMSNorm + ``apply_partial_rotary`` in BF16 math), at the model's shapes:
- ``gated_rms_norm``: 32 GDN value heads x 128, BF16 and FP32 weights;
- ``rms_norm_rope``: the attention query (16 heads x 256, a column chunk of the
  q|gate projection), key (2 x 256, contiguous) and indexer query (4 x 128, a column
  slice of the index q|k projection), rotary width 64.
Decode batches 1, 8, 16 and a 2048-token prompt. Reports the fraction of elements that
differ and the differences above one BF16 ulp (the kernels differ from the chains only
by the order of the sum of squares and the rsqrt implementation; see ``passed``),
checks captured-graph replay against eager bit for bit at decode batches 1 and 16
(``graph_checks``), then times both paths under CUDA graphs.

    python tests/bench_qwen4_norms.py --out results/norms.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

_PATH = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4" / "norms.py"
_SPEC = importlib.util.spec_from_file_location("qwen4_norms_bench", _PATH)
norms = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = norms
_SPEC.loader.exec_module(norms)
_GRAPH_SPEC = importlib.util.spec_from_file_location(
    "qwen4_graph_check_norms", Path(__file__).resolve().parent / "qwen4_graph_check.py"
)
_graph = importlib.util.module_from_spec(_GRAPH_SPEC)
_GRAPH_SPEC.loader.exec_module(_graph)
graph_matches_eager = _graph.graph_matches_eager

EPS, ROTARY = 1e-6, 64
GDN_HEADS, GDN_DIM = 32, 128
ROPE_CASES = ("query", "key", "index_query")


def head_view(case: str, projected: torch.Tensor) -> torch.Tensor:
    """The model's [B, T, H, D] head view of a projection output (Qwen4Attention)."""
    batch, tokens = projected.shape[:2]
    if case == "query":  # q_proj: 16 heads x (256 query | 256 gate)
        return projected.view(batch, tokens, 16, 512).chunk(2, dim=-1)[0]
    if case == "key":  # k_proj: 2 heads x 256
        return projected.view(batch, tokens, 2, 256)
    # index_qk_proj: 4 query heads x 128, then the 128-d key
    return projected[..., : 4 * 128].reshape(batch, tokens, 4, 128)


PROJECTION_WIDTH = {"query": 16 * 512, "key": 2 * 256, "index_query": 5 * 128}
# (batch, tokens): decode rows are [B, 1, H, D], a prompt is [1, T, H, D]
LAYOUTS = ((1, 1), (8, 1), (16, 1), (1, 2048))


def gated_reference(x, gate, weight, eps):
    dtype = x.dtype
    hidden = x.float()
    hidden = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + eps)
    hidden = weight * hidden.to(dtype)
    return (hidden * torch.sigmoid(gate.float())).to(dtype)


def rope_reference(x, weight, eps, cos, sin):
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    normed = (normalized * (1.0 + weight.float())).to(x.dtype)
    rotary = cos.shape[-1]
    head, rest = normed[..., :rotary], normed[..., rotary:]
    first, second = head.chunk(2, dim=-1)
    turned = torch.cat((-second, first), dim=-1)
    return torch.cat((head * cos + turned * sin, rest), dim=-1)


def compare(got: torch.Tensor, want: torch.Tensor) -> dict:
    diff = (got.float() - want.float()).abs()
    ulp = want.float().abs().clamp_min(2.0**-126) * 2.0**-7
    row_max = want.float().abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
    return {
        "mismatch_frac": float((diff != 0).float().mean()),
        "max_abs_diff": float(diff.max()),
        "max_diff_over_row_max": float((diff / row_max).max()),
        "over_one_ulp": int((diff > ulp).sum()),
        "finite": bool(torch.isfinite(got.float()).all()),
        "shape_ok": tuple(got.shape) == tuple(want.shape),
    }


def gated_problem(tokens: int, weight_dtype: torch.dtype, seed: int = 0) -> tuple:
    generator = torch.Generator().manual_seed(seed)
    rows = tokens * GDN_HEADS
    x = (torch.randn(rows, GDN_DIM, generator=generator) * 0.3).bfloat16().cuda()
    gate = torch.randn(rows, GDN_DIM, generator=generator).bfloat16().cuda()
    weight = (1.0 + 0.1 * torch.randn(GDN_DIM, generator=generator)).to(weight_dtype).cuda()
    return x, gate, weight


def rope_problem(case: str, batch: int, tokens: int, seed: int = 0) -> tuple:
    generator = torch.Generator().manual_seed(seed)
    scale = 3.0 if case == "key" else 1.0  # a different magnitude per case
    projected = torch.randn(batch, tokens, PROJECTION_WIDTH[case], generator=generator) * scale
    x = head_view(case, projected.bfloat16().cuda())
    weight = (0.1 * torch.randn(x.shape[-1], generator=generator)).bfloat16().cuda()
    positions = torch.randint(0, 40000, (batch, tokens), generator=generator).cuda()
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, ROTARY, 2, dtype=torch.float32).cuda() / ROTARY))
    freqs = positions.float().unsqueeze(-1) * inv_freq
    embedded = torch.cat((freqs, freqs), dim=-1)
    cos = embedded.cos().bfloat16()[:, :, None]
    sin = embedded.sin().bfloat16()[:, :, None]
    return x, weight, cos, sin


def checks() -> list[dict]:
    results = []
    for tokens in (1, 8, 16, 2048):
        for dtype in (torch.bfloat16, torch.float32):
            x, gate, weight = gated_problem(tokens, dtype)
            got = norms.gated_rms_norm(x, gate, weight, EPS)
            results.append(
                {"op": "gated", "tokens": tokens, "weight": str(dtype),
                 **compare(got, gated_reference(x, gate, weight, EPS))}
            )
    for batch, tokens in LAYOUTS:
        for case in ROPE_CASES:
            x, weight, cos, sin = rope_problem(case, batch, tokens)
            got = norms.rms_norm_rope(x, weight, EPS, cos, sin)
            results.append(
                {"op": f"rope_{case}", "batch": batch, "tokens": tokens,
                 "strides": list(x.stride()),
                 **compare(got, rope_reference(x, weight, EPS, cos, sin))}
            )
    return results


def graph_checks() -> list[dict]:
    """Captured replay against eager at the decode layouts the engine captures."""
    results = []
    for tokens in (1, 16):
        x, gate, weight = gated_problem(tokens, torch.bfloat16)
        new = gated_problem(tokens, torch.bfloat16, seed=1)
        results.append({
            "op": "gated", "tokens": tokens,
            "graph_equals_eager": graph_matches_eager(
                lambda a, g, w: norms.gated_rms_norm(a, g, w, EPS), (x, gate, weight), new),
        })
        for case in ROPE_CASES:
            args = rope_problem(case, tokens, 1)
            new = rope_problem(case, tokens, 1, seed=1)
            results.append({
                "op": f"rope_{case}", "batch": tokens,
                "graph_equals_eager": graph_matches_eager(
                    lambda a, w, c, s: norms.rms_norm_rope(a, w, EPS, c, s), args, new),
            })
    return results


def graph_us(fn, replays: int = 500) -> float:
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


def bench(tokens: int) -> dict:
    x, gate, weight = gated_problem(tokens, torch.bfloat16, seed=1)
    report = {
        "tokens": tokens,
        "gated_fused_us": graph_us(lambda: norms.gated_rms_norm(x, gate, weight, EPS)),
        "gated_chain_us": graph_us(lambda: gated_reference(x, gate, weight, EPS)),
    }
    for case in ROPE_CASES:
        q, w, cos, sin = rope_problem(case, tokens, 1, seed=1)  # decode rows
        report[f"{case}_fused_us"] = graph_us(lambda: norms.rms_norm_rope(q, w, EPS, cos, sin))
        report[f"{case}_chain_us"] = graph_us(lambda: rope_reference(q, w, EPS, cos, sin))
    return report


MAX_MISMATCH_FRAC = 1e-4
MAX_DIFF_OVER_ROW_MAX = 2.0**-5


def passed(result: dict) -> bool:
    """Finite, right shape, at most 1e-4 of elements differ, and no element by more than
    four BF16 ulps of its row's largest magnitude.

    A different sum-of-squares order flips the BF16 normalized value by one ulp now and
    then; the rotary's ``x * cos - y * sin`` can cancel and turn that into a large
    difference relative to the output element itself, so the size bound is relative to
    the row, not the element. A flipped normalized value moves an output by at most about
    one ulp of the row's scale.
    """
    return (
        result["finite"]
        and result["shape_ok"]
        and result["mismatch_frac"] <= MAX_MISMATCH_FRAC
        and result["max_diff_over_row_max"] <= MAX_DIFF_OVER_ROW_MAX
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results/norms.json")
    parser.add_argument("--checks-only", action="store_true", help="skip the timing")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
    report["checks"] = checks()
    report["graph"] = graph_checks()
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
