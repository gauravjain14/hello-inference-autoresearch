"""Inputs for one Qwen4 QSA prefill layer (H_q=16, H_kv=2, D=256, H_idx=4, D_idx=128, rotary=64, block=4, page=128).

Realistic mode generates temporally correlated indexer queries and structured block keys (attention sinks +
low-rank semantic clusters + local smoothness) so adjacent queries share ~60-75% of their top-512 blocks,
matching real LLM QSA behavior. Low-overlap mode uses independent random queries to test worst-case sparsity.
Page tables (units, page_rows) are randomly permuted across the KV arena and layer=1 (non-zero) is tested.
"""
import math

import torch

HEADS = 16
KV_HEADS = 2
HEAD_DIM = 256
IDX_HEADS = 4
IDX_DIM = 128
ROTARY = 64
BLOCK = 4
TOP_BLOCKS = 512
PAGE = 128
LAYERS = 2
LAYER = 1
EPS = 1e-6


def make(seed, n_queries, context, overlap="realistic", device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    total_tokens = context + n_queries
    num_blocks = total_tokens // BLOCK
    num_pages = (total_tokens + PAGE - 1) // PAGE

    num_units = num_pages * LAYERS + 3
    page_perm = torch.randperm(num_pages, generator=g, device=device)
    units = (page_perm * LAYERS).to(torch.int32)
    idx_perm = torch.randperm(num_pages, generator=g, device=device)
    page_rows = (idx_perm * (LAYERS * PAGE)).to(torch.int32)

    keys = torch.randn(num_units, PAGE, KV_HEADS, HEAD_DIM, generator=g, device=device).bfloat16()
    values = torch.randn(num_units, PAGE, KV_HEADS, HEAD_DIM, generator=g, device=device).bfloat16()

    query = torch.randn(n_queries, HEADS, HEAD_DIM, generator=g, device=device).bfloat16()
    gate = torch.randn(n_queries, HEADS, HEAD_DIM, generator=g, device=device).bfloat16()

    num_idx_rows = num_pages * LAYERS * PAGE + PAGE
    index_rows = torch.randn(num_idx_rows, IDX_DIM, generator=g, device=device).bfloat16()

    if overlap == "realistic" and num_blocks > 0:
        rank = 16
        basis = torch.randn(rank, IDX_DIM, generator=g, device=device) / math.sqrt(rank)
        blk_latent = torch.randn(num_blocks, rank, generator=g, device=device)
        if num_blocks >= 16:
            n16 = (num_blocks // 16) * 16
            smooth = blk_latent[:n16].view(-1, 16, rank).mean(dim=1, keepdim=True).expand(-1, 16, rank).reshape(n16, rank)
            blk_latent[:n16] = blk_latent[:n16] * 0.5 + smooth
        tok_keys = (blk_latent @ basis).unsqueeze(1).expand(num_blocks, BLOCK, IDX_DIM).reshape(num_blocks * BLOCK, IDX_DIM)
        tok_keys = tok_keys + 0.35 * torch.randn(num_blocks * BLOCK, IDX_DIM, generator=g, device=device)
        tok_ids = torch.arange(num_blocks * BLOCK, device=device)
        dst = page_rows[tok_ids // PAGE].long() + LAYER * PAGE + (tok_ids % PAGE)
        index_rows[dst] = tok_keys.bfloat16()

        n_groups = (n_queries + 31) // 32
        q_group = torch.randn(n_groups, IDX_HEADS, rank, generator=g, device=device)
        q_latent = q_group.unsqueeze(1).expand(n_groups, 32, IDX_HEADS, rank).reshape(-1, IDX_HEADS, rank)[:n_queries]
        q_latent = q_latent + 0.15 * torch.randn(n_queries, IDX_HEADS, rank, generator=g, device=device)
        index_query = (q_latent @ basis + 0.1 * torch.randn(n_queries, IDX_HEADS, IDX_DIM, generator=g, device=device)).bfloat16()
    else:
        index_query = torch.randn(n_queries, IDX_HEADS, IDX_DIM, generator=g, device=device).bfloat16()

    positions = torch.arange(context, context + n_queries, dtype=torch.int64, device=device)
    k_norm_w = (torch.randn(IDX_DIM, generator=g, device=device) * 0.1).bfloat16()

    inv_freq = 1.0 / (10_000_000.0 ** (torch.arange(0, ROTARY, 2, dtype=torch.float32, device=device) / ROTARY))
    starts = torch.arange(num_blocks, dtype=torch.float32, device=device) * BLOCK
    freqs = starts.unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    block_cos = emb.cos().bfloat16()
    block_sin = emb.sin().bfloat16()

    return (
        query,
        gate,
        index_query,
        keys,
        values,
        index_rows,
        units,
        page_rows,
        positions,
        k_norm_w,
        block_cos,
        block_sin,
        LAYER,
    )
