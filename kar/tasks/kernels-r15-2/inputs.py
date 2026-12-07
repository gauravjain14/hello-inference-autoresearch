"""Inputs of one Qwen4 full-attention (QSA) decode layer's sparse attention (Qwen/Qwen4-35B-A3B-FP8: 16 query heads,
2 KV heads, head dim 256, BF16 KV cache in 128-token pages; indexer budget 2048 tokens = top 512 blocks of 4 tokens).

Returns (query, gate, keys, values, units, selected, positions):
  query     [B, 16, 256] BF16   q after q_norm + partial RoPE (O(1) per element, as an RMS-normed head)
  gate      [B, 16, 256] BF16   the gate half of q_proj's output: a strided view (row stride 16*512, head stride 512),
                                exactly as the model slices it
  keys      [U, 128, 2, 256]    BF16 views of the KV arena: unit u holds 128 tokens' keys, then 128 tokens' values
  values    [U, 128, 2, 256]    (values = keys + 128*2*256 elements; equal strides)
  units     [B, pages] int64    this layer's KV unit of each 128-token page of the row (pages scattered over the arena,
                                as the slab allocator leaves them; the engine passes layer 0's unit plus the layer)
  selected  [B, 512] int64      the indexer's top-k block ids, best first. The first min((p+1)//4, 512) are distinct
                                complete blocks of the row; ids past that count are garbage (torch.topk over -inf
                                scores) and must never be read: here 10**9.
  positions [B] int64           each query's position p; the row attends its selected blocks plus the tail block
                                (p+1)//4 holding (p+1)%4 tokens (the current token included).

Positions are a deterministic function of the shape (opmodel.py needs them); the seed draws the data.
edge: None | "sharp" (query x 6: near one-hot softmax rows)
"""
import torch

HEADS, KV_HEADS, DIM, BLOCK, PAGE, TOP = 16, 2, 256, 4, 128, 512
SPACING = 2  # arena units per row page: neighbouring pages of a row are never adjacent units


def positions_for(rows, base, spread):
    return [base + (row * 37) % spread for row in range(rows)]


def make(seed, rows, base, spread, edge=None, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    positions = positions_for(rows, base, spread)
    pages = (max(positions) + 1 + PAGE - 1) // PAGE
    arena_units = rows * pages * SPACING
    kv = torch.randn(arena_units, 2, PAGE, KV_HEADS, DIM, generator=g, device=device).bfloat16()
    order = torch.randperm(rows * pages, generator=g, device=device)
    units = (order * SPACING + 1).view(rows, pages)
    selected = torch.full((rows, TOP), 10**9, dtype=torch.long, device=device)
    for row, position in enumerate(positions):
        complete = (position + 1) // BLOCK
        count = min(complete, TOP)
        if count:
            selected[row, :count] = torch.randperm(complete, generator=g, device=device)[:count]
    query = torch.randn(rows, HEADS, DIM, generator=g, device=device)
    if edge == "sharp":
        query = query * 6.0
    projected = torch.randn(rows, HEADS, 2 * DIM, generator=g, device=device).bfloat16()
    return (
        query.bfloat16(),
        projected[..., DIM:],
        kv[:, 0],
        kv[:, 1],
        units,
        selected,
        torch.tensor(positions, dtype=torch.long, device=device),
    )
