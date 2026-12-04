"""The FP8 indexer's decode logits (vllm_indexer.decode_scores: DeepGEMM's sm90 paged MQA logits, verify rows
flattened to next_n = 1) on 1x H200 at 16, 96 and 192 rows (six verify rows per sequence) and 8k to 100k keys: time
per call (CUDA graph replay), with what it reads and computes, one record per case to $ARC_OPTEST_REPORT. For the
knowledge lane's floor: each row reads its sequence's whole index K (rows x keys x 132 B); shared across a sequence's
six rows it would be read once (sequences x keys x 132 B); the math is rows x keys x 64 heads x 128 x 2 FLOP (FP8).
B-1 rank 0 measured 13 us per call at 6 rows and 500 us at 192 rows at 100k context.
"""

import json
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="sm90 DeepGEMM",
)
DEVICE = torch.device("cuda", 0)
HEADS, KEY_BYTES, BLOCK = 64, 132, 64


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


@pytest.mark.parametrize("rows", [16, 96, 192])
@pytest.mark.parametrize("keys", [8192, 32768, 100_000])
def test_decode_logits_timing(rows, keys):
    import deep_gemm

    from resin_models_cuda.deepseek_v41 import vllm_indexer as V

    seqs = -(-rows // 6)
    per_seq = -(-keys // BLOCK)
    g = torch.Generator(device=DEVICE).manual_seed(rows + keys)
    blocks = torch.empty(seqs * per_seq, BLOCK, 1, KEY_BYTES, dtype=torch.uint8, device=DEVICE)
    values = (torch.randn(seqs * per_seq, BLOCK, 128, generator=g, device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
    flat = blocks.view(seqs * per_seq, -1)
    flat[:, : BLOCK * 128] = values.view(torch.uint8).reshape(seqs * per_seq, -1)
    flat[:, BLOCK * 128 :] = torch.ones(seqs * per_seq, BLOCK, device=DEVICE).view(torch.uint8).reshape(
        seqs * per_seq, -1)
    seq_of_row = torch.arange(rows, device=DEVICE) // 6
    table = (seq_of_row[:, None] * per_seq + torch.arange(per_seq, device=DEVICE)[None, :]).int()
    lengths = (keys - 5 + torch.arange(rows, device=DEVICE) % 6).clamp(max=keys).int()
    q = (torch.randn(rows, HEADS, 128, generator=g, device=DEVICE)).to(torch.float8_e4m3fn)
    weights = torch.rand(rows, HEADS, generator=g, device=DEVICE)
    schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None], BLOCK, deep_gemm.get_num_sms())
    width = 1 << 20
    us = _time(_graph(lambda: V.decode_scores(q, weights, blocks, table, lengths, schedule, width)))
    flat_bytes = rows * keys * KEY_BYTES
    shared_bytes = seqs * keys * KEY_BYTES
    flops = rows * keys * HEADS * 128 * 2
    record("index_logits_timing", rows=rows, keys=keys, us=us, k_bytes_flattened=flat_bytes,
           k_bytes_shared=shared_bytes, flops=flops, tb_per_s_flattened=flat_bytes / us / 1e6,
           tflops=flops / us / 1e6, floor_shared_bw_us=shared_bytes / 3.5e6, floor_fp8_us=flops / 1.5e9)
