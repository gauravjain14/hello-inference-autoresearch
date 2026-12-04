"""RESIN_M_SOURCE_TO_LENGTH on 1x H200: the CED candidate source over each row's visible blocks
(vllm_indexer.select_candidate_blocks_to_length: bounded block scores, DeepSelect) against the full-width source
(select_candidate_blocks: every block of the decode graph's width, torch.topk), one record per case to
$ARC_OPTEST_REPORT: the candidate sets per row (equal unless block maxima tie at the 2,048th place: the case counts
such rows), and each path's time per call (CUDA graph replay). B-1 measured the full-width source at about 0.45 ms
per call at 192 rows (block scores 0.076 ms + torch.topk's radix kernels), the same at 512 and 100k context.
"""

import json
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9, reason="sm90 DeepSelect")
DEVICE = torch.device("cuda", 0)
BLOCK, CANDIDATES = 8, 2048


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


def _time(graph, n=20):
    for _ in range(3):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / n * 1e3


def case(rows, width, length, seed):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    lengths = (length - torch.arange(rows, device=DEVICE) % 6).clamp(min=1).int()
    logits = torch.randn(rows, width, generator=g, device=DEVICE)
    cols = torch.arange(width, device=DEVICE)
    logits.masked_fill_(cols[None, :] >= lengths[:, None], float("nan"))  # DeepGEMM leaves them unwritten
    return logits, lengths


def _sets(candidates):
    return [frozenset(x for x in row if x >= 0) for row in candidates.tolist()]


@pytest.mark.parametrize("rows,width,length", [(16, 1 << 20, 8192), (96, 1 << 20, 100_000), (192, 1 << 20, 100_000),
                                               (192, 1 << 19, 32_768), (192, 1 << 20, 512), (6, 1 << 16, 9000)])
def test_bounded_source_selects_the_same_sets(rows, width, length):
    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    logits, lengths = case(rows, width, length, seed=rows + length)
    full = torch.empty(rows, CANDIDATES, dtype=torch.int32, device=DEVICE)
    bounded = torch.empty_like(full)
    V.select_candidate_blocks(logits, None, lengths, CANDIDATES, BLOCK, full)
    V.select_candidate_blocks_to_length(logits, lengths, CANDIDATES, BLOCK, bounded)
    a, b = _sets(full), _sets(bounded)
    differ = sum(x != y for x, y in zip(a, b))
    t_full = _time(_graph(lambda: V.select_candidate_blocks(logits, None, lengths, CANDIDATES, BLOCK, full)))
    t_bounded = _time(_graph(lambda: V.select_candidate_blocks_to_length(logits, lengths, CANDIDATES, BLOCK, bounded)))
    entry = {"rows": rows, "width": width, "length": length, "rows_differing": differ,
             "sizes_equal": [len(x) for x in a] == [len(y) for y in b], "full_us": t_full, "bounded_us": t_bounded,
             "saved_us": t_full - t_bounded}
    record("source_to_length", **entry)
    assert differ == 0 and entry["sizes_equal"], entry
