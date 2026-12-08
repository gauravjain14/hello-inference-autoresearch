"""Deterministic input generator matching Qwen4-35B-A3B-FP8 QSA prefill geometry and paged arena layout.

Returns the 11-tensor tuple passed to `kernel_fn`:
  (query, gate, index_query, keys, values, index_rows, page_rows, units, positions, norm_weight, block_cos, block_sin)
"""
import math
import torch

HEADS = 16
KV_HEADS = 2
DIM = 256
INDEX_HEADS = 4
INDEX_DIM = 128
ROTARY = 64
BLOCK = 4
TOP = 512
PAGE = 128
DENSE_LIMIT = (TOP + 1) * BLOCK - 2  # 2050
LAYER = 1
FULL_LAYERS = 3


def make(seed: int, context: int, seq_len: int, device: str = "cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    start_pos = max(context, DENSE_LIMIT + 1)
    end_pos = context + seq_len
    n_queries = end_pos - start_pos
    assert n_queries > 0, f"shape context={context}, seq_len={seq_len} has no sparse queries"

    total_tokens = end_pos
    num_blocks = total_tokens // BLOCK
    # Match qsa_decode.unit_rows: cover tail block after num_blocks complete blocks.
    num_pages = ((num_blocks + 1) * BLOCK + PAGE - 1) // PAGE

    # Scattered page table (non-trivial permutation across non-zero units) matching Qwen4CacheArena.
    # Each page block has FULL_LAYERS KV units + 1 index unit (stride = FULL_LAYERS + 1).
    block_units = FULL_LAYERS + 1
    total_units = (num_pages + 2) * block_units
    perm = torch.randperm(num_pages, generator=g, device=device) + 1  # skip unit-block 0
    # Layer 0 KV unit for each logical page: [1, num_pages]
    units = (perm * block_units).unsqueeze(0).to(torch.int64).contiguous()
    # Index rows layout: each KV unit has 2 * PAGE * KV_HEADS * DIM = 131072 BF16 elements = 1024 index rows of dim 128.
    rows_per_unit = (2 * PAGE * KV_HEADS * DIM) // INDEX_DIM
    page_rows = ((perm * block_units + FULL_LAYERS) * rows_per_unit).unsqueeze(0).to(torch.int64).contiguous()

    # Keys-then-values strided storage matching Qwen4CacheArena.
    unit_elements = 2 * PAGE * KV_HEADS * DIM
    page_elements = PAGE * KV_HEADS * DIM
    # Keep KV values well-conditioned (std ~ 0.25) so softmax outputs stay well-scaled.
    kv_storage = (torch.randn(total_units * unit_elements, generator=g, device=device) * 0.25).to(torch.bfloat16)
    page_shape = (total_units, PAGE, KV_HEADS, DIM)
    page_stride = (unit_elements, KV_HEADS * DIM, DIM, 1)
    keys = torch.as_strided(kv_storage, page_shape, page_stride)
    values = torch.as_strided(kv_storage, page_shape, page_stride, storage_offset=page_elements)

    # Index rows [total_units * rows_per_unit, INDEX_DIM] BF16 with realistic block structure + clean top-k separation.
    # Build smooth key patterns across blocks so adjacent queries naturally share ~70-85% of top-512 blocks
    # (as real transformer prompts do), with a small per-block deterministic energy ramp avoiding ties.
    index_rows = (torch.randn(total_units * rows_per_unit, INDEX_DIM, generator=g, device=device) * 0.2).to(
        torch.bfloat16
    )
    # Write structured raw index keys for LAYER into the active logical pages.
    # Use a low-rank topic mixture across blocks + unique block fingerprint so top-k ranking is crisp and realistic.
    n_topics = 16
    topic_vecs = torch.randn(n_topics, INDEX_DIM, generator=g, device=device)
    topic_vecs = topic_vecs / topic_vecs.norm(dim=-1, keepdim=True)
    # Assign each block smoothly varying topic weights + deterministic rank-separating gain.
    blk_ids = torch.arange(num_blocks, device=device, dtype=torch.float32)
    phase = blk_ids[:, None] * (2.0 * math.pi / max(num_blocks, 1)) * torch.arange(1, n_topics + 1, device=device)
    blk_topic_w = torch.sin(phase) + 0.5 * torch.cos(phase * 1.7 + 0.3)
    blk_base = (blk_topic_w @ topic_vecs) * 0.35
    # Add distinct per-block noise so no two blocks tie in score.
    blk_base = blk_base + torch.randn(num_blocks, INDEX_DIM, generator=g, device=device) * 0.15
    # Scatter to the 4 tokens of each block at LAYER.
    toks = torch.arange(num_blocks * BLOCK, device=device, dtype=torch.int64)
    idx_addr = page_rows[0, toks // PAGE] + LAYER * PAGE + (toks % PAGE)
    raw_k = blk_base.repeat_interleave(BLOCK, dim=0) + torch.randn(
        num_blocks * BLOCK, INDEX_DIM, generator=g, device=device
    ) * 0.05
    index_rows[idx_addr] = raw_k.to(torch.bfloat16)

    # Smoothly varying index queries across adjacent tokens (8-token windows share a dominant topic + small drift).
    q_pos_f = torch.arange(n_queries, device=device, dtype=torch.float32)
    win = (q_pos_f / 12.0)[:, None]
    q_topic_w = torch.sin(win * torch.arange(1, n_topics + 1, device=device) * 0.13) + 0.5 * torch.cos(
        win * torch.arange(1, n_topics + 1, device=device) * 0.07 + 0.5
    )
    iq_base = (q_topic_w @ topic_vecs).unsqueeze(1).expand(-1, INDEX_HEADS, -1)
    index_query = (
        iq_base * 0.6 + torch.randn(n_queries, INDEX_HEADS, INDEX_DIM, generator=g, device=device) * 0.25
    ).to(torch.bfloat16).contiguous()

    query = (torch.randn(n_queries, HEADS, DIM, generator=g, device=device) * 0.25).to(torch.bfloat16).contiguous()
    gate = (torch.randn(n_queries, HEADS, DIM, generator=g, device=device) * 0.5).to(torch.bfloat16).contiguous()
    positions = torch.arange(start_pos, end_pos, dtype=torch.int64, device=device).contiguous()
    norm_weight = (torch.randn(INDEX_DIM, generator=g, device=device) * 0.1).to(torch.bfloat16).contiguous()

    # Real RoPE frequencies for block starts (0, 4, 8, ...).
    inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, ROTARY, 2, dtype=torch.float32, device=device) / ROTARY))
    block_starts = torch.arange(num_blocks, dtype=torch.float32, device=device) * BLOCK
    freqs = block_starts[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    block_cos = emb.cos().to(torch.bfloat16).contiguous()
    block_sin = emb.sin().to(torch.bfloat16).contiguous()

    return (
        query,
        gate,
        index_query,
        keys,
        values,
        index_rows,
        page_rows,
        units,
        positions,
        norm_weight,
        block_cos,
        block_sin,
    )
