"""Compulsory bytes and flops per call: the attended tokens' keys and values for both KV heads read once (BF16), the
query, gate, block ids and page units read once, the BF16 output written once. FLOPs: Q.K^T and P.V on BF16 tensor
cores (16 heads x 256 dims per token)."""
from geometry import BLOCK, DIM, HEADS, KV_HEADS, PAGE, TOP, positions_for


def _tokens(position):
    complete, tail = divmod(position + 1, BLOCK)
    return min(complete, TOP) * BLOCK + tail


def min_bytes(rows, base, spread, edge=None):
    positions = positions_for(rows, base, spread)
    tokens = sum(_tokens(p) for p in positions)
    pages = (max(positions) + PAGE) // PAGE
    kv = tokens * KV_HEADS * DIM * 2 * 2
    small = rows * (2 * HEADS * DIM * 2 + TOP * 8 + pages * 8 + 8)
    return {"read": kv + small, "write": rows * HEADS * DIM * 2}


def flops(rows, base, spread, edge=None):
    tokens = sum(_tokens(p) for p in positions_for(rows, base, spread))
    return {"tc_bf16": 2 * 2 * tokens * HEADS * DIM}
