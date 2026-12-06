"""Inputs of one Qwen4 GDN decode layer (Qwen/Qwen4-35B-A3B-FP8: hidden 2048, 16 key heads, 32 value heads,
K = V = 128, conv width 4; the GDN projections are BF16 in the checkpoint).

x [B, 2048] BF16 (the hyper-connection's mixed input), w_in [12352, 2048] BF16 = [in_proj_qkv | in_proj_z | in_proj_a |
in_proj_b] rows (the engine's merged layout), conv_w [8192, 1, 4] BF16, A_log / dt_bias [32] BF16, norm_w [128] BF16,
w_out [2048, 4096] BF16, state [B, 32, 128, 128] FP32, conv_state [B, 8192, 3] BF16. Scales follow a trained layer:
projection outputs O(1), decays exp(g) in (0, 1), states O(0.1).

edge: None | "saturate" (large a: softplus past its x > 20 branch, decay ~0; large b: beta ~1)
"""
import torch

HIDDEN, H, HV, K, V, W = 2048, 16, 32, 128, 128, 4
CONV = 2 * H * K + HV * V
N_IN = CONV + HV * V + 2 * HV


def make(seed, rows, edge=None, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape, std=1.0):
        return torch.randn(*shape, generator=g, device=device) * std

    x = randn(rows, HIDDEN).bfloat16()
    w_in = randn(N_IN, HIDDEN, std=0.02)
    if edge == "saturate":
        w_in[CONV + HV * V:] *= 60.0                     # |a|, |b| ~ 50: softplus linear branch, sigmoid saturated
    w_in = w_in.bfloat16()
    conv_w = randn(CONV, 1, W, std=0.3).bfloat16()
    A_log = (torch.rand(HV, generator=g, device=device) * 2.7).bfloat16()
    dt_bias = randn(HV, std=0.5).bfloat16()
    norm_w = (1.0 + randn(V, std=0.1)).bfloat16()
    w_out = randn(HIDDEN, HV * V, std=0.02).bfloat16()
    state = randn(rows, HV, K, V, std=0.05).float()
    conv_state = randn(rows, CONV, W - 1).bfloat16()
    return x, w_in, conv_w, A_log, dt_bias, norm_w, w_out, state, conv_state
