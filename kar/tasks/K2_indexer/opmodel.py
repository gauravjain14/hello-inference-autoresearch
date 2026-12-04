"""Compulsory DRAM bytes and math per call (K2).

Bytes: q (BF16), positions, lengths, one cos/sin row per position, the BF16 weights, the block-table entries of the
pages each request uses, every visible index key once per request (68 B: its rows share the keys; CED: the union of its
rows' candidate blocks), the CED candidate lists; out: the sorted top-512 scores per row (fp32), plus the top-2048
block scores for the CED source. No logits buffer.
Flops: per visible (row, key) pair, 32 heads x 128 x 2 on FP8 tensor cores (e2m1 values are exact in e4m3; the UE8M0
scales apply per 32 at promotion), and 32 x 2 fp32 for the relu'd head-weighted sum. The streaming selection (about
one compare per logit) is not counted."""
from inputs import counts


def min_bytes(batch, next_n, ctx, ratio=1, mode="dense", edge=None):
    c = counts(batch, next_n, ctx, ratio, mode, edge)
    rows = c["rows"]
    read = (rows * 32 * 128 * 2 + rows * 8 + rows * 64 * 4 + rows * 32 * 2 + c["table"] * 4 + c["unique"] * 68
            + (rows * 2048 * 4 if mode == "ced" else 0))
    return {"read": read, "write": rows * 512 * 4 + (rows * 2048 * 4 if mode == "source" else 0)}


def flops(batch, next_n, ctx, ratio=1, mode="dense", edge=None):
    c = counts(batch, next_n, ctx, ratio, mode, edge)
    return {"tc_fp8": c["pairs"] * 32 * 128 * 2, "fp32": c["pairs"] * 32 * 2}
