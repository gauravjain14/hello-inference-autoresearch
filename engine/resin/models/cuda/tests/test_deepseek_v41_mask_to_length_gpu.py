"""RESIN_M_MASK_TO_LENGTH on 1x H200: the CED consumer's candidate mask bounded by each row's causal end
(vllm_indexer.apply_candidate_mask_to_length) against the full-width mask (apply_candidate_mask), one record per case
to $ARC_OPTEST_REPORT.

(a) the decode top-k (hopper.topk_indices, DeepSelect on sm90) selects bit-identical indices after either mask, at
    decode widths (a graph's causal capacity) and row lengths well under them;
(b) time per call of each mask (CUDA graph replay) at 16, 96 and 192 rows (B-1 measured the full-width mask at
    446 us per call at 192 rows, the same at 512 and 100k context), and of the decode top-k after it (DeepSelect),
    for the comparison with vLLM's cooperative/persistent top-k (infra/bench/ds_router_indexer_vllm.py).
"""

import json
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="sm90 indexer kernels",
)
DEVICE = torch.device("cuda", 0)
BLOCK, CANDIDATES, TOPK = 8, 2048, 512


def record(name, **metrics):
    row = {"test": name, "gpu": torch.cuda.get_device_name(0), **metrics}
    path = os.environ.get("ARC_OPTEST_REPORT")
    if path:
        with open(path, "a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
    print(json.dumps(row, default=float))


def case(rows, width, length, seed):
    """Logits [rows, width] (NaN past each row's length, as DeepGEMM leaves them), lengths near `length` (verify
    rows of one sequence differ by one), and the source's candidates: min(2048, blocks) visible blocks per row with
    the newest pinned."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    lengths = (length - (torch.arange(rows, device=DEVICE) % 6)).clamp(min=1).int()
    logits = torch.randn(rows, width, generator=g, device=DEVICE)
    cols = torch.arange(width, device=DEVICE)
    logits.masked_fill_(cols[None, :] >= lengths[:, None], float("nan"))
    blocks = (lengths + BLOCK - 1) // BLOCK
    scores = torch.rand(rows, int(blocks.max()), generator=g, device=DEVICE)
    scores.masked_fill_(torch.arange(scores.shape[1], device=DEVICE)[None, :] >= blocks[:, None], -1.0)
    scores.scatter_(1, (blocks - 1).long()[:, None], 2.0)
    k = min(CANDIDATES, scores.shape[1])
    top = scores.topk(k, dim=1)
    candidates = torch.full((rows, CANDIDATES), -1, dtype=torch.int32, device=DEVICE)
    candidates[:, :k] = torch.where(top.values >= 0, top.indices, -1).int()
    return logits, lengths, candidates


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


def _time(graph, n=50):
    for _ in range(3):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / n * 1e3


@pytest.mark.parametrize("rows,width,length", [(16, 1 << 20, 8192), (96, 1 << 20, 100_000), (192, 1 << 19, 32_768),
                                               (192, 1 << 20, 100_000), (7, 1 << 16, 65_536)])
def test_topk_after_the_bounded_mask_is_bit_identical(rows, width, length):
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V
    from resin_models_cuda.deepseek_v41.hopper import topk_indices

    logits, lengths, candidates = case(rows, width, length, seed=rows + width + length)
    full, bounded = logits.clone(), logits.clone()
    V.apply_candidate_mask(full, None, lengths, candidates, BLOCK)
    V.apply_candidate_mask_to_length(bounded, None, lengths, candidates, BLOCK)
    below = torch.arange(width, device=DEVICE)[None, :] < lengths[:, None]
    same_below = bool(torch.equal(bounded[below], full[below]))
    a, b = topk_indices(full, TOPK, lengths), topk_indices(bounded, TOPK, lengths)
    entry = {"rows": rows, "width": width, "length": length, "values_below_end_equal": same_below,
             "topk_equal": bool(torch.equal(a, b))}
    record("mask_to_length_topk", **entry)
    assert entry["values_below_end_equal"] and entry["topk_equal"], entry


@pytest.mark.parametrize("rows", [16, 96, 192])
@pytest.mark.parametrize("width,length", [(1 << 20, 100_000), (1 << 20, 8192), (1 << 19, 32_768), (1 << 20, 512)])
def test_timing(rows, width, length):
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    logits, lengths, candidates = case(rows, width, length, seed=1)
    work = logits.clone()
    full = _time(_graph(lambda: V.apply_candidate_mask(work, None, lengths, candidates, BLOCK)))
    bounded = _time(_graph(lambda: V.apply_candidate_mask_to_length(work, None, lengths, candidates, BLOCK)))
    from resin_models_cuda.deepseek_v41.hopper import topk_indices

    topk = _time(_graph(lambda: topk_indices(work, TOPK, lengths)))
    record("mask_to_length_timing", rows=rows, width=width, length=length, full_us=full, bounded_us=bounded,
           saved_us=full - bounded, deepselect_topk_us=topk)
