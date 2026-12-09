"""Reference and exact (FP64) implementations of Qwen4 QSA prefill for one layer.

Matches engine/resin/models/cuda/resin_models_cuda/qwen4/{attention.py,indexing.py} op for op:
1. block_keys: gather 4 raw index keys per block -> FP32 mean -> BF16 -> one-centered RMSNorm -> BF16 -> NeoX partial RoPE -> BF16.
2. select_blocks: FP32 Q@K^T -> ReLU -> sum over 4 indexer heads -> * 1/sqrt(128) -> causal mask -> top-512 block indices.
3. Block-sparse GQA attention (16 Q heads, 2 KV heads, D=256, scale=1/sqrt(256)) over each query's selected blocks + tail tokens.
4. Output gate: bf16(attended) * bf16(sigmoid(gate)) reshaped to [N, 4096].
"""
import math

import torch

HEADS = 16
KV_HEADS = 2
GROUP = HEADS // KV_HEADS
HEAD_DIM = 256
IDX_HEADS = 4
IDX_DIM = 128
ROTARY = 64
BLOCK = 4
TOP_BLOCKS = 512
PAGE = 128
EPS = 1e-6
SCALE = HEAD_DIM**-0.5


def _block_keys(index_rows, page_rows, layer, num_blocks, k_norm_w, block_cos, block_sin):
    if num_blocks == 0:
        return index_rows.new_empty((0, IDX_DIM))
    device = index_rows.device
    tokens = torch.arange(num_blocks * BLOCK, device=device)
    addr = page_rows[tokens // PAGE].long() + layer * PAGE + (tokens % PAGE)
    raw = index_rows[addr]
    pooled = raw.view(num_blocks, BLOCK, IDX_DIM).float().mean(1).to(raw.dtype)
    normed = (
        pooled.float()
        * torch.rsqrt(pooled.float().square().mean(-1, keepdim=True) + EPS)
        * (1.0 + k_norm_w.float())
    ).to(raw.dtype)
    head, rest = normed[..., :ROTARY], normed[..., ROTARY:]
    first, second = head.chunk(2, dim=-1)
    turned = torch.cat((-second, first), dim=-1)
    return torch.cat((head * block_cos + turned * block_sin, rest), dim=-1)


def _select_blocks(index_query, k_block, positions, query_chunk=1024):
    count = index_query.shape[0]
    num_blocks = k_block.shape[0]
    top = min(TOP_BLOCKS, num_blocks)
    complete = torch.div(positions + 1, BLOCK, rounding_mode="floor")
    if top == 0:
        return torch.empty((count, 0), dtype=torch.int64, device=index_query.device), torch.zeros_like(complete)
    valid_cols = torch.arange(num_blocks, device=index_query.device)
    inv_sqrt = 1.0 / math.sqrt(IDX_DIM)
    kf_t = k_block.float().t()
    chunks = []
    for start in range(0, count, query_chunk):
        end = min(count, start + query_chunk)
        scores = torch.matmul(index_query[start:end].float(), kf_t)
        scores = torch.relu(scores).sum(1) * inv_sqrt
        valid = valid_cols[None, :] < complete[start:end, None]
        scores = torch.where(valid, scores, float("-inf"))
        chunks.append(torch.topk(scores, top, dim=-1).indices)
    return torch.cat(chunks, dim=0), torch.clamp(complete, max=top)


def _gather_attend_chunk(q_chunk, g_chunk, keys, values, units, layer, sel_chunk, cnt_chunk, pos_chunk, *, fp64=False):
    c, top = sel_chunk.shape
    device = q_chunk.device
    complete = torch.div(pos_chunk + 1, BLOCK, rounding_mode="floor")
    tail = torch.remainder(pos_chunk + 1, BLOCK)
    blocks = torch.cat((sel_chunk, complete[:, None]), dim=1)
    offsets = torch.arange(BLOCK, device=device)
    tokens = blocks[:, :, None] * BLOCK + offsets[None, None, :]
    col_idx = torch.arange(top, device=device)
    valid_sel = (col_idx[None, :] < cnt_chunk[:, None])[:, :, None].expand(c, top, BLOCK)
    valid_tail = (offsets[None, :] < tail[:, None])[:, None, :]
    valid = torch.cat((valid_sel, valid_tail), dim=1).reshape(c, (top + 1) * BLOCK)
    flat_tok = torch.where(valid, tokens.reshape(c, -1), 0)
    page_idx = torch.div(flat_tok, PAGE, rounding_mode="floor")
    tok_in_page = torch.remainder(flat_tok, PAGE)
    unit_idx = units[page_idx].long() + layer
    k_g = keys[unit_idx, tok_in_page]
    v_g = values[unit_idx, tok_in_page]
    q_r = q_chunk.view(c, KV_HEADS, GROUP, HEAD_DIM)
    k_r = k_g.permute(0, 2, 1, 3)
    v_r = v_g.permute(0, 2, 1, 3)
    if fp64:
        logits = torch.matmul(q_r.double(), k_r.double().transpose(-1, -2)) * SCALE
        logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        out = torch.matmul(probs, v_r.double()).reshape(c, HEADS * HEAD_DIM)
        return out * torch.sigmoid(g_chunk.reshape(c, HEADS * HEAD_DIM).double())
    logits = torch.matmul(q_r.float(), k_r.float().transpose(-1, -2)) * SCALE
    logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))
    probs = torch.softmax(logits, dim=-1).to(q_chunk.dtype)
    attended = torch.matmul(probs.float(), v_r.float()).to(q_chunk.dtype).reshape(c, HEADS * HEAD_DIM)
    return attended * torch.sigmoid(g_chunk.reshape(c, HEADS * HEAD_DIM))


def reference(
    query, gate, index_query, keys, values, index_rows, units, page_rows, positions, k_norm_w, block_cos, block_sin, layer
):
    num_blocks = block_cos.shape[0]
    k_block = _block_keys(index_rows, page_rows, layer, num_blocks, k_norm_w, block_cos, block_sin)
    selected, counts = _select_blocks(index_query, k_block, positions)
    n = query.shape[0]
    out = torch.empty((n, HEADS * HEAD_DIM), dtype=query.dtype, device=query.device)
    chunk = 256
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        out[start:end] = _gather_attend_chunk(
            query[start:end],
            gate[start:end],
            keys,
            values,
            units,
            layer,
            selected[start:end],
            counts[start:end],
            positions[start:end],
            fp64=False,
        )
    return out


def exact(
    query, gate, index_query, keys, values, index_rows, units, page_rows, positions, k_norm_w, block_cos, block_sin, layer
):
    """FP64 evaluation keeping the reference's BF16 block-key rounding points, with FP64 indexer, softmax, PV, and gate."""
    num_blocks = block_cos.shape[0]
    k_block = _block_keys(index_rows, page_rows, layer, num_blocks, k_norm_w, block_cos, block_sin)
    count = index_query.shape[0]
    top = min(TOP_BLOCKS, num_blocks)
    complete = torch.div(positions + 1, BLOCK, rounding_mode="floor")
    if top == 0:
        selected = torch.empty((count, 0), dtype=torch.int64, device=query.device)
        counts = torch.zeros_like(complete)
    else:
        valid_cols = torch.arange(num_blocks, device=query.device)
        inv_sqrt = 1.0 / math.sqrt(IDX_DIM)
        kd_t = k_block.double().t()
        sel_chunks = []
        for start in range(0, count, 512):
            end = min(count, start + 512)
            scores = torch.matmul(index_query[start:end].double(), kd_t)
            scores = torch.relu(scores).sum(1) * inv_sqrt
            valid = valid_cols[None, :] < complete[start:end, None]
            scores = torch.where(valid, scores, float("-inf"))
            sel_chunks.append(torch.topk(scores, top, dim=-1).indices)
        selected = torch.cat(sel_chunks, dim=0)
        counts = torch.clamp(complete, max=top)
    out = torch.empty((count, HEADS * HEAD_DIM), dtype=torch.float64, device=query.device)
    chunk = 128
    for start in range(0, count, chunk):
        end = min(count, start + chunk)
        out[start:end] = _gather_attend_chunk(
            query[start:end],
            gate[start:end],
            keys,
            values,
            units,
            layer,
            selected[start:end],
            counts[start:end],
            positions[start:end],
            fp64=True,
        )
    return out
