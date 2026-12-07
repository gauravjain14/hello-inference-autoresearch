"""Known-good: the HC step in two Triton kernels around one cuBLAS GEMM.

1. ``_inject_norm``: hyper + bf16(output * w_prev) and the per-stream RMSNorm, one program per (row, stream); writes
   the new hyper into the packed output and the normed streams to a BF16 scratch.
2. cuBLAS: projected = normed @ [down; inject].T  [T, 260] (FP32 accumulate, BF16 out).
3. ``_mix``: per (row block, column block): silu(down / 4) -> up GEMM over K = 256 (FP32 accumulate, BF16 round) ->
   sigmoid -> * normed -> mean over the 4 streams; column block 0 also writes the inject weights and the pad.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

HIDDEN, STREAMS, LOWRANK = 2048, 4, 256
WIDTH = HIDDEN * STREAMS
PACKED = WIDTH + HIDDEN + 8
EPS = 1e-6


@triton.jit
def _inject_norm(hyper, output, w_prev, norm_w, packed, normed, eps,
                 HIDDEN: tl.constexpr, STREAMS: tl.constexpr, PACKED: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    stream = tl.program_id(1)
    cols = tl.arange(0, HIDDEN)
    x = tl.load(hyper + row * (STREAMS * HIDDEN) + stream * HIDDEN + cols).to(tl.float32)
    block = tl.load(output + row * HIDDEN + cols).to(tl.float32)
    w = tl.load(w_prev + row * STREAMS + stream).to(tl.float32)
    added = (block * w).to(tl.bfloat16).to(tl.float32)
    x = (x + added).to(tl.bfloat16)
    tl.store(packed + row * PACKED + stream * HIDDEN + cols, x)
    xf = x.to(tl.float32)
    inverse = tl.rsqrt(tl.sum(xf * xf, axis=0) / HIDDEN + eps)
    scale = 1.0 + tl.load(norm_w + stream * HIDDEN + cols).to(tl.float32)
    tl.store(normed + row * (STREAMS * HIDDEN) + stream * HIDDEN + cols, (xf * inverse * scale).to(tl.bfloat16))


@triton.jit
def _mix(projected, up_w, normed, packed, rows,
         HIDDEN: tl.constexpr, STREAMS: tl.constexpr, LOWRANK: tl.constexpr, PACKED: tl.constexpr,
         BLOCK_ROWS: tl.constexpr, BLOCK_COLUMNS: tl.constexpr, BLOCK_K: tl.constexpr):
    PROJ: tl.constexpr = LOWRANK + STREAMS
    block_c = tl.program_id(0)
    row_ids = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    live = row_ids < rows
    rows64 = row_ids.to(tl.int64)
    lanes = tl.arange(0, STREAMS * BLOCK_COLUMNS)
    features = (lanes // BLOCK_COLUMNS) * HIDDEN + block_c * BLOCK_COLUMNS + lanes % BLOCK_COLUMNS
    acc = tl.zeros([BLOCK_ROWS, STREAMS * BLOCK_COLUMNS], dtype=tl.float32)
    for k0 in tl.static_range(0, LOWRANK, BLOCK_K):
        inner = k0 + tl.arange(0, BLOCK_K)
        raw = tl.load(projected + rows64[:, None] * PROJ + inner[None, :], mask=live[:, None], other=0.0)
        scaled = (raw.to(tl.float32) / STREAMS).to(tl.bfloat16).to(tl.float32)
        act = (scaled / (1.0 + tl.exp(-scaled))).to(tl.bfloat16)
        w = tl.load(up_w + features[:, None] * LOWRANK + inner[None, :])
        acc = tl.dot(act, tl.trans(w), acc)
    up = acc.to(tl.bfloat16).to(tl.float32)
    gate = (1.0 / (1.0 + tl.exp(-up))).to(tl.bfloat16).to(tl.float32)
    values = tl.load(normed + rows64[:, None] * (STREAMS * HIDDEN) + features[None, :], mask=live[:, None],
                     other=0.0).to(tl.float32)
    products = (gate * values).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(tl.reshape(products, [BLOCK_ROWS, STREAMS, BLOCK_COLUMNS]), axis=1)
    columns = block_c * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    tl.store(packed + rows64[:, None] * PACKED + STREAMS * HIDDEN + columns[None, :],
             (total / STREAMS).to(tl.bfloat16), mask=live[:, None])
    if block_c == 0:
        tail = tl.arange(0, 8)
        logits = tl.load(projected + rows64[:, None] * PROJ + LOWRANK + tail[None, :],
                         mask=live[:, None] & (tail[None, :] < STREAMS), other=0.0).to(tl.float32)
        scaled = (logits / STREAMS).to(tl.bfloat16).to(tl.float32)
        weight = (1.0 / (1.0 + tl.exp(-scaled))).to(tl.bfloat16).to(tl.float32) * 2.0
        weight = tl.where(tail[None, :] < STREAMS, weight, 0.0)
        tl.store(packed + rows64[:, None] * PACKED + STREAMS * HIDDEN + HIDDEN + tail[None, :],
                 weight.to(tl.bfloat16), mask=live[:, None])


BLOCK_ROWS, BLOCK_COLUMNS, BLOCK_K = 64, 32, 64


def kernel_fn(hyper, output, w_prev, norm_w, projection, up_w):
    T = hyper.shape[0]
    packed = torch.empty(T, PACKED, dtype=torch.bfloat16, device=hyper.device)
    normed = torch.empty(T, WIDTH, dtype=torch.bfloat16, device=hyper.device)
    _inject_norm[(T, STREAMS)](hyper, output, w_prev, norm_w, packed, normed, EPS,
                               HIDDEN=HIDDEN, STREAMS=STREAMS, PACKED=PACKED, num_warps=8)
    projected = F.linear(normed, projection)
    grid = (HIDDEN // BLOCK_COLUMNS, triton.cdiv(T, BLOCK_ROWS))
    _mix[grid](projected, up_w, normed, packed, T,
               HIDDEN=HIDDEN, STREAMS=STREAMS, LOWRANK=LOWRANK, PACKED=PACKED,
               BLOCK_ROWS=BLOCK_ROWS, BLOCK_COLUMNS=BLOCK_COLUMNS, BLOCK_K=BLOCK_K, num_warps=8, num_stages=2)
    return packed
