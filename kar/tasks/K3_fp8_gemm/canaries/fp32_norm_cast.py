"""Canary: a fused RMSNorm prologue that casts the fp32 normed values straight to FP8, skipping the BF16 rounding of
the norm output that the checkpoint (and the engine) apply before the block-32 cast. Every other step is exact.
~10x the reference's mean error on the norm shapes; the evaluator must reject it."""
import torch


def _quant(v):
    b = v.unflatten(-1, (-1, 32))
    amax = b.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    return ((b / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


def kernel_fn(x, x_scale, norm_w, w, s, eps):
    v = x.float()
    if norm_w.numel():
        v = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * norm_w.float()       # no BF16 rounding
    q = _quant(v)
    n = w.shape[1]
    f = torch.exp2(s.float() - 127).repeat_interleave(32, 1)[:, :n].repeat_interleave(32, 2)
    wd = w.float() * f
    return torch.bmm(q.transpose(0, 1), wd.transpose(1, 2)).transpose(0, 1).bfloat16().contiguous()
