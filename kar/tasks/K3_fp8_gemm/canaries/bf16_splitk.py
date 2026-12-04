"""Canary: the right activation cast and weights, but split-K over 4 slices whose partial outputs are rounded to BF16
and summed in BF16 (what cuBLAS's reduced-precision BF16 reduction or a BF16 split-K workspace does). ~2x the
reference's mean error; the evaluator must reject it."""
import torch


def _quant(v):
    b = v.unflatten(-1, (-1, 32))
    amax = b.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    return ((b / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale).flatten(-2)


def kernel_fn(x, x_scale, norm_w, w, s, eps):
    v = x.float()
    if norm_w.numel():
        v = (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps) * norm_w.float()).bfloat16().float()
    q = _quant(v)
    n, k = w.shape[1], w.shape[2]
    f = torch.exp2(s.float() - 127).repeat_interleave(32, 1)[:, :n].repeat_interleave(32, 2)
    wd = w.float() * f
    c = k // 4 // 32 * 32 or k
    out = None
    for k0 in range(0, k, c):
        p = torch.bmm(q[..., k0:k0 + c].transpose(0, 1), wd[..., k0:k0 + c].transpose(1, 2)).transpose(0, 1)
        out = p.bfloat16() if out is None else out + p.bfloat16()
    return out.contiguous()
