"""RESIN_M_FUSED_ALIGN on 1x H200: vllm_moe.moe_align_block_size in one program (_align_small) against the three-kernel
path, at DeepSeek-V4.1's decode route counts (6 routes a row: 6, 16, 24, 96, 192 and 341 rows), EP4 (96 of 384 experts
local) and every expert local, the block sizes Humming's tuning picks, with and without the scatter index; padding ids
(num_experts, Resin's EP transport fill) are not routes. One record per case to $ARC_OPTEST_REPORT, with each path's
time per call (CUDA graph replay). Equal means: the same padded total, block ids and scatter index, the sentinel in the
same slots, and in each expert's segment the same set of routes (their order follows atomic arrival on both paths).
"""

import json
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9, reason="H200")
DEVICE = torch.device("cuda", 0)
EXPERTS, TOPK = 384, 6


def record(name, **metrics):
    row = {"test": name, "gpu": torch.cuda.get_device_name(0), **metrics}
    path = os.environ.get("ARC_OPTEST_REPORT")
    if path:
        with open(path, "a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
    print(json.dumps(row, default=float))


def _graph(fn):
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def _time(graph, n=200):
    for _ in range(5):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / n * 1e3


def _segments(sorted_ids, expert_ids, num_padded, block):
    total = int(num_padded.item())
    blocks = expert_ids[: total // block].tolist()
    out = {}
    for b, e in enumerate(blocks):
        out.setdefault(e, []).extend(sorted_ids[b * block:(b + 1) * block].tolist())
    return {e: sorted(v) for e, v in out.items()}, total


@pytest.mark.parametrize("rows", [1, 6, 16, 24, 96, 192, 341])
@pytest.mark.parametrize("block", [16, 32, 64])
@pytest.mark.parametrize("local", [96, 384])
def test_fused_alignment_matches_and_times(rows, block, local):
    from resin_models_cuda.deepseek_v41.vllm_moe import moe_align_block_size

    g = torch.Generator(device=DEVICE).manual_seed(rows * 7 + block + local)
    ids = torch.stack([torch.randperm(EXPERTS, generator=g, device=DEVICE)[:TOPK] for _ in range(rows)]).int()
    ids[::5, -1] = EXPERTS  # the EP transport's padding id: not a route
    start = 96 if local == 96 else 0
    expert_map = torch.full((EXPERTS,), -1, dtype=torch.int32, device=DEVICE)
    expert_map[start:start + local] = torch.arange(local, dtype=torch.int32, device=DEVICE)
    scatter = local != EXPERTS and ids.numel() > 2 * 132
    call = (ids, block, EXPERTS, expert_map, local)
    three = moe_align_block_size(*call, return_scatter_idx=scatter, fused=False)
    one = moe_align_block_size(*call, return_scatter_idx=scatter, fused=True)
    seg3, total3 = _segments(*three[:3], block)
    seg1, total1 = _segments(*one[:3], block)
    sentinel = ids.numel()
    entry = {"rows": rows, "routes": ids.numel(), "block": block, "local": local, "scatter": scatter,
             "padded_equal": total1 == total3, "blocks_equal": bool(torch.equal(one[1][: total3 // block],
                                                                                    three[1][: total3 // block])),
             "blocks_tail_equal": bool(torch.equal(one[1], three[1])),
             "segments_equal": seg1 == seg3,
             "sentinels_equal": bool(torch.equal(one[0] == sentinel, three[0] == sentinel)),
             "scatter_equal": (not scatter) or bool(torch.equal(one[3], three[3])),
             "three_us": _time(_graph(lambda: moe_align_block_size(*call, return_scatter_idx=scatter, fused=False))),
             "one_us": _time(_graph(lambda: moe_align_block_size(*call, return_scatter_idx=scatter, fused=True)))}
    record("fused_align", **entry)
    assert all(entry[k] for k in ("padded_equal", "blocks_equal", "blocks_tail_equal", "segments_equal",
                                  "sentinels_equal", "scatter_equal")), entry
