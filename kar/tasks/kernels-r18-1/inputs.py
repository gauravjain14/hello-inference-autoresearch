"""Inputs of one Qwen4 prefill hyper-connection step (Qwen/Qwen4-35B-A3B-FP8: hidden 2048, hc_count 4, hc_lowrank
256; the HC weights are BF16 in the checkpoint).

hyper [T, 8192] BF16 (4 residual streams of 2048), output [T, 2048] BF16 (the previous block's output), w_prev [T, 4]
BF16 (its inject weights 2*sigmoid(.), in (0, 2)), norm_w [8192] BF16 (one-centered: the scale is 1 + norm_w),
projection [260, 8192] BF16 (= [input_mix_weight_down (256); block_inject_weight (4)], the engine's fused layout),
up_w [8192, 256] BF16 (input_mix_weight_up). Scales give O(1) down projections and O(1) up projections.

edge: None | "large" (residual streams grown to O(30), as deep layers carry) | "zero_rows" (every 7th row of hyper
and output zero: the norm sees only eps)
"""
import torch

HIDDEN, STREAMS, LOWRANK = 2048, 4, 256
WIDTH = HIDDEN * STREAMS


def make(seed, rows, edge=None, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape, std=1.0):
        return torch.randn(*shape, generator=g, device=device) * std

    hyper = randn(rows, WIDTH)
    output = randn(rows, HIDDEN)
    if edge == "large":
        hyper = hyper * 30.0
    if edge == "zero_rows":
        hyper[::7] = 0.0
        output[::7] = 0.0
    w_prev = (2.0 * torch.sigmoid(randn(rows, STREAMS))).bfloat16()
    norm_w = randn(WIDTH, std=0.1).bfloat16()
    projection = randn(LOWRANK + STREAMS, WIDTH, std=0.02).bfloat16()
    up_w = randn(WIDTH, LOWRANK, std=0.1).bfloat16()
    return hyper.bfloat16(), output.bfloat16(), w_prev, norm_w, projection, up_w
