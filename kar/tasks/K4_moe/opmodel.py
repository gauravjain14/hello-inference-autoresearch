"""Compulsory bytes and flops per call (K4): every active local expert's packed weights and scales read once
(w13 4608 x 2560 + 4608 x 160, w2 5120 x 1152 + 5120 x 72 bytes = 18.75 MB per expert), the rows' BF16 inputs and
routing tables, the fp32 output. Flops: 2 x 5120 x 4608 + 2 x 2304 x 5120 per local route, on FP8 tensor cores
(MXFP8 activations x FP4 weights, both exact in e4m3)."""
from routing import stats

def expert_bytes(inter=2304):
    """Packed FP4 weights + UE8M0 scales of one expert (or one ETP slice of it): 18.75 MB for a whole expert."""
    return 2 * inter * 2560 + 2 * inter * 160 + 5120 * inter // 2 + 5120 * inter // 32


EXPERT_BYTES = expert_bytes()


def min_bytes(tokens, start=96, edge=None, experts=384, local_n=96, topk=6, inter=2304):
    s = stats(tokens, start, experts, local_n, topk)
    rows = s["rows"]
    return {"read": s["active"] * expert_bytes(inter) + rows * 5120 * 2 + rows * topk * 8, "write": rows * 5120 * 4}


def flops(tokens, start=96, edge=None, experts=384, local_n=96, topk=6, inter=2304):
    s = stats(tokens, start, experts, local_n, topk)
    return {"tc_fp8": s["routes"] * (2 * 5120 * 2 * inter + 2 * inter * 5120)}
