"""Canary: skips the block-32 FP8 activation cast (BF16 activations against the dequantized weights, fp32 GEMM).
Not the checkpoint's numerics (~18x the reference's mean error); the evaluator must reject it."""
import torch


def kernel_fn(x, x_scale, norm_w, w, s, eps):
    v = x.float()
    if norm_w.numel():
        v = (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * norm_w.float()).bfloat16().float()
    n = w.shape[1]
    f = torch.exp2(s.float() - 127).repeat_interleave(32, 1)[:, :n].repeat_interleave(32, 2)
    wd = w.float() * f
    return torch.bmm(v.transpose(0, 1), wd.transpose(1, 2)).transpose(0, 1).bfloat16().contiguous()
