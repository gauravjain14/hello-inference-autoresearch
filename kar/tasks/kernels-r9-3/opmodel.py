"""Compulsory bytes and flops per call: both BF16 weight matrices read once (w_in 12352 x 2048, w_out 2048 x 4096 =
67.4 MB), the FP32 state read and written once per row (2 MiB each way), the conv window and small vectors; FLOPs of
the two GEMMs on BF16 tensor cores and the recurrence in FP32."""
HIDDEN, HV, K, V, CONV = 2048, 32, 128, 128, 8192
N_IN = CONV + HV * V + 2 * HV


def min_bytes(rows, edge=None):
    weights = 2 * (N_IN * HIDDEN + HIDDEN * HV * V) + 2 * (CONV * 4 + 2 * HV + V)
    state = rows * HV * K * V * 4
    conv = rows * CONV * 3 * 2
    # The packed output stores y and the conv window as FP32 (4 bytes per value).
    return {"read": weights + state + conv + rows * HIDDEN * 2, "write": state + 2 * conv + rows * HIDDEN * 4}


def flops(rows, edge=None):
    return {"tc_bf16": 2 * rows * HIDDEN * (N_IN + HV * V), "fp32": rows * HV * K * V * 7}
