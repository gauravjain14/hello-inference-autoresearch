"""Compulsory DRAM bytes and tensor-core flops per call (K3).

Bytes: the e4m3 weights (1 B each) and their UE8M0 block scales (1 B per 32 x 32 block) read once, the BF16 input rows
and RMSNorm weight read once, the BF16 output written once. Flops: 2 x m x g x n x k on FP8 tensor cores (the
activations are quantized to e4m3 and the weights are e4m3; the RMSNorm and the cast are O(m k) CUDA-core work)."""


def min_bytes(m, n, k, g=1, norm=False, act=None, edge=None, fp8_in=False):
    weights = g * n * k + g * ((n + 31) // 32) * (k // 32)
    x_bytes = m * g * (k + k // 32) if fp8_in else m * g * k * 2
    read = weights + x_bytes + (k * 2 if norm else 0)
    return {"read": read, "write": m * g * n * 2}


def flops(m, n, k, g=1, norm=False, act=None, edge=None, fp8_in=False):
    return {"tc_fp8": 2 * m * g * n * k}
