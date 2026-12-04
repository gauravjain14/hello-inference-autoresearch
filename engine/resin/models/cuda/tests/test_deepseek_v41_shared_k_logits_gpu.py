"""RESIN_M_SHARED_K_LOGITS on 1x H200: shared_k_logits.shared_k_scores (each sequence's index K read once for its
next_n verify rows) against vllm_indexer.decode_scores (DeepGEMM's sm90 paged MQA logits, rows flattened), one record
per case to $ARC_OPTEST_REPORT:

(a) logits of every column below each row's length close to DeepGEMM's (FP8 products, FP32 sums in another order),
    columns past the length not written, and the decode top-512 (hopper.topk_indices) overlapping DeepGEMM's;
(b) time per call of both (CUDA graph replay) at 6, 96 and 192 rows (next_n 6) over 8k-100k keys.
"""

import json
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9, reason="sm90 DeepGEMM")
DEVICE = torch.device("cuda", 0)
HEADS, KEY_BYTES, BLOCK, TOPK = 64, 132, 64, 512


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


def case(rows, keys, next_n, seed):
    """Index cache blocks (FP8 values, power-of-two FP32 scales), each sequence's own blocks in a shuffled order, the
    flattened rows' table (a sequence's rows share it), causal lengths of verify rows, FP8 queries and weights."""
    seqs = rows // next_n
    per_seq = -(-keys // BLOCK)
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    n = seqs * per_seq
    flat = torch.empty(n, BLOCK * KEY_BYTES, dtype=torch.uint8, device=DEVICE)
    values = (torch.randn(n, BLOCK, 128, generator=g, device=DEVICE) * 2).to(torch.float8_e4m3fn)
    scales = torch.exp2(torch.randint(-6, 1, (n, BLOCK), generator=g, device=DEVICE).float())
    flat[:, : BLOCK * 128] = values.view(torch.uint8).reshape(n, -1)
    flat[:, BLOCK * 128:] = scales.view(torch.uint8).reshape(n, -1)
    blocks = flat.view(n, BLOCK, 1, KEY_BYTES)
    order = torch.randperm(n, generator=g, device=DEVICE).int()
    seq_tables = order.view(seqs, per_seq)
    table = seq_tables.repeat_interleave(next_n, dim=0).contiguous()
    lengths = (keys - (next_n - 1) + torch.arange(rows, device=DEVICE) % next_n).clamp(min=1).int()
    q = (torch.randn(rows, HEADS, 128, generator=g, device=DEVICE) * 2).to(torch.float8_e4m3fn)
    weights = torch.rand(rows, HEADS, generator=g, device=DEVICE) * 0.1
    return blocks, table, lengths, q, weights


@pytest.mark.parametrize("rows,keys,next_n", [(6, 8192, 6), (96, 32_768, 6), (192, 100_000, 6), (5, 1000, 5),
                                              (7, 70, 7), (8, 4096, 8), (12, 777, 2), (3, 129, 3)])
def test_logits_match_deepgemm(rows, keys, next_n):
    import deep_gemm

    from resin_models_cuda.deepseek_v41 import vllm_indexer as V
    from resin_models_cuda.deepseek_v41.hopper import topk_indices
    from resin_models_cuda.deepseek_v41.shared_k_logits import shared_k_scores

    blocks, table, lengths, q, weights = case(rows, keys, next_n, seed=rows + keys)
    width = -(-keys // 1024) * 1024
    schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None], BLOCK, deep_gemm.get_num_sms())
    ref = V.decode_scores(q, weights, blocks, table, lengths, schedule, width)
    out = torch.full((rows, width), float("nan"), device=DEVICE)
    shared_k_scores(q, weights, blocks, table, lengths, width, next_n, out=out)
    below = torch.arange(width, device=DEVICE)[None, :] < lengths[:, None]
    diff = (out[below] - ref[below]).abs()
    scale = ref[below].abs().clamp(min=1e-3)
    k = min(TOPK, int(lengths.min()))
    a, b = topk_indices(ref.clone(), k, lengths), topk_indices(out.clone(), k, lengths)
    overlap = sum(len(set(x.tolist()) & set(y.tolist())) for x, y in zip(a, b)) / max(1, a.numel())
    entry = {"rows": rows, "keys": keys, "next_n": next_n, "max_abs": float(diff.max()),
             "max_rel": float((diff / scale).max()), "mean_rel": float((diff / scale).mean()),
             "past_length_untouched": bool(torch.isnan(out[~below]).all()), "topk_overlap": overlap}
    record("shared_k_logits_match", **entry)
    assert entry["past_length_untouched"] and entry["max_rel"] < 1e-2 and overlap >= 0.999, entry


@pytest.mark.parametrize("rows", [6, 96, 192])
@pytest.mark.parametrize("keys", [8192, 32_768, 100_000])
def test_timing(rows, keys):
    import deep_gemm

    from resin_models_cuda.deepseek_v41 import vllm_indexer as V
    from resin_models_cuda.deepseek_v41.shared_k_logits import shared_k_scores

    blocks, table, lengths, q, weights = case(rows, keys, 6, seed=1)
    width = 1 << 20
    schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None], BLOCK, deep_gemm.get_num_sms())
    out = torch.empty(rows, width, device=DEVICE)
    deepgemm = _time(_graph(lambda: V.decode_scores(q, weights, blocks, table, lengths, schedule, width)))
    shared = _time(_graph(lambda: shared_k_scores(q, weights, blocks, table, lengths, width, 6, out=out)))
    flops = rows * keys * HEADS * 128 * 2
    record("shared_k_logits_timing", rows=rows, keys=keys, deepgemm_us=deepgemm, shared_us=shared,
           ratio=shared / deepgemm, shared_tflops=flops / shared / 1e6,
           k_bytes_once=rows // 6 * keys * KEY_BYTES)
