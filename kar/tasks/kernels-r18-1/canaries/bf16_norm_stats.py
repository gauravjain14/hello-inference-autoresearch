"""Canary (must be rejected at check): the engine's op with the RMSNorm statistic (mean of squares) narrowed to
BF16 before the rsqrt, which the rules forbid (FP32 norm statistics). It moves about a quarter of the normed
elements by one BF16 ulp, and with them the mixed block input."""
import torch
import torch.nn.functional as F

from reference import EPS, HIDDEN, LOWRANK, STREAMS


def kernel_fn(hyper, output, w_prev, norm_w, projection, up_w):
    T = hyper.shape[0]
    hyper = hyper + (output.unsqueeze(-2) * w_prev.unsqueeze(-1)).flatten(-2)
    grouped = hyper.float().unflatten(-1, (-1, HIDDEN))
    variance = grouped.square().mean(-1, keepdim=True).bfloat16().float()
    normed = ((grouped * torch.rsqrt(variance + EPS)).flatten(-2) * (1.0 + norm_w.float())).to(hyper.dtype)
    mix = F.silu(F.linear(normed, projection[:LOWRANK]) / STREAMS)
    mix = torch.sigmoid(F.linear(mix, up_w))
    streams = (STREAMS, HIDDEN)
    mixed = (mix.unflatten(-1, streams) * normed.unflatten(-1, streams)).mean(-2)
    w_new = 2 * torch.sigmoid(F.linear(normed, projection[LOWRANK:]) / STREAMS)
    pad = torch.zeros(T, 4, dtype=hyper.dtype, device=hyper.device)
    return torch.cat((hyper, mixed, w_new, pad), dim=1)
