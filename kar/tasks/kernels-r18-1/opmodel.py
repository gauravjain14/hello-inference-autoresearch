"""Compulsory bytes and flops per call: hyper [T, 8192], output [T, 2048] and w_prev read once (BF16), the weights
once (projection 260 x 8192 and up 8192 x 256 BF16, norm 8192), the packed BF16 output [T, 10248] written once; the
normed streams are an intermediate a fully fused kernel never stores. FLOPs: the down|inject GEMM (K = 8192, N = 260)
and the up GEMM (K = 256, N = 8192) on BF16 tensor cores."""
HIDDEN, STREAMS, LOWRANK = 2048, 4, 256
WIDTH = HIDDEN * STREAMS
PACKED = WIDTH + HIDDEN + 8


def min_bytes(rows, edge=None):
    weights = 2 * ((LOWRANK + STREAMS) * WIDTH + WIDTH * LOWRANK + WIDTH)
    return {"read": weights + rows * 2 * (WIDTH + HIDDEN + STREAMS), "write": rows * 2 * PACKED}


def flops(rows, edge=None):
    return {"tc_bf16": 2 * rows * WIDTH * (LOWRANK + STREAMS) + 2 * rows * LOWRANK * WIDTH, "fp32": rows * WIDTH * 12}
