"""Compulsory DRAM bytes and tensor-core flops per call (K1).

Bytes: q in, output out (BF16), every distinct cache row touched once (528 B FP8 window/draft rows, 288 B FP4 rows),
the int32 index lists, positions, the cos/sin rows of each position, the sink.
Flops: per valid (query row, key) pair, 64 heads x 512 x 2 for QK^T and the same for PV (BF16 tensor cores; the keys
are dequantized exactly into BF16)."""
from inputs import counts


def min_bytes(batch, q, ext, ctx, ratio=1, width=512, edge=None):
    c = counts(batch, q, ext, ctx, ratio, width, edge)
    rows = c["rows"]
    ext_row = 288 if ext == "fp4" else 528
    ext_w = 0 if ext == "none" else width
    read = (rows * 64 * 512 * 2 + c["win_unique"] * 528 + c["ext_unique"] * ext_row
            + rows * (128 + ext_w) * 4 + rows * 4 + rows * 64 * 4 + 64 * 4)
    return {"read": read, "write": rows * 64 * 512 * 2}


def flops(batch, q, ext, ctx, ratio=1, width=512, edge=None):
    c = counts(batch, q, ext, ctx, ratio, width, edge)
    return {"tc_bf16": (c["win_valid"] + c["ext_valid"]) * 64 * 512 * 4}
