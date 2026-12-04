"""The checkpoint's reference math, in reference precision: a drop-in `kernel` module for the checkpoint's own
`inference/model.py` (fidelity gate part 2, the absolute 1e-5 bar).

Quantization points are the checkpoint's own: `act_quant` and `fp4_act_quant` are its TileLang kernels, unchanged
(elementwise, bit-exact on sm90). Everything that accumulates is recomputed in FP64 from exactly dequantized operands
(E4M3 x UE8M0 and E2M1 x UE8M0 are exact in FP64) and rounded once to the output dtype the checkpoint's kernel writes:
  fp8_gemm / fp4_gemm   C = A @ B^T in FP64 -> default dtype (BF16)
  sparse_attn           softmax over the gathered keys plus the sink, P.V in FP64 (no BF16 rounding of P) -> BF16
  hc_split_sinkhorn     sigmoid / softmax / Sinkhorn in FP64 -> FP32
The reference kernels' own internal roundings (FP32 accumulators, BF16 P in sparse_attn) are accumulation details,
not recipe quantization, so the reference drops them.
"""
from __future__ import annotations

import importlib.util
import os

import torch

_TILELANG = None
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _tilelang():
    global _TILELANG
    if _TILELANG is None:
        path = os.path.join(os.environ["ARC_CKPT_INFERENCE"], "kernel.py")
        spec = importlib.util.spec_from_file_location("ckpt_kernel_tilelang", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _TILELANG = module
    return _TILELANG


def act_quant(*args, **kwargs):
    return _tilelang().act_quant(*args, **kwargs)


def fp4_act_quant(*args, **kwargs):
    return _tilelang().fp4_act_quant(*args, **kwargs)


def _scale64(s: torch.Tensor) -> torch.Tensor:
    return s.to(torch.float32).double()


def _dequant_rows(x: torch.Tensor, s: torch.Tensor, block: int) -> torch.Tensor:
    """x [M, K] (fp8 or fp64 values), s [M, K // block] -> FP64 [M, K]."""
    m, k = x.shape
    return (x.double().view(m, k // block, block) * _scale64(s).view(m, k // block, 1)).view(m, k)


def _fp4_values(b: torch.Tensor) -> torch.Tensor:
    """float4_e2m1fn_x2 [N, K // 2] -> FP64 [N, K]; the low nibble is the first element (convert.py)."""
    u8 = b.view(torch.uint8)
    table = torch.tensor(FP4_VALUES, dtype=torch.float64, device=b.device)
    return torch.stack((table[(u8 & 0x0F).long()], table[(u8 >> 4).long()]), -1).flatten(-2)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    k = a.size(-1)
    m = a.numel() // k
    n = b.size(0)
    A = _dequant_rows(a.reshape(m, k), a_s.reshape(m, -1), block_size)
    sb = _scale64(b_s).repeat_interleave(block_size, 0)[:n].repeat_interleave(block_size, 1)[:, :k]
    B = b.double() * sb
    return (A @ B.T).to(torch.get_default_dtype()).view(*a.shape[:-1], n)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    k = a.size(-1)
    m = a.numel() // k
    n = b.size(0)
    A = _dequant_rows(a.reshape(m, k), a_s.reshape(m, -1), act_block_size)
    B = _fp4_values(b) * _scale64(b_s).repeat_interleave(32, 1)
    return (A @ B.T).to(torch.get_default_dtype()).view(*a.shape[:-1], n)


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale, chunk: int = 256):
    """q [b, m, h, d] BF16, kv [b, n, d] BF16, attn_sink [h] FP32, topk_idxs [b, m, k] int32 (-1 = none)."""
    b, m, h, d = q.shape
    out = torch.empty_like(q)
    sink = attn_sink.double()
    for bi in range(b):
        kvb = kv[bi].double()
        for start in range(0, m, chunk):
            idx = topk_idxs[bi, start:start + chunk].long()
            valid = idx >= 0
            keys = kvb[idx.clamp(min=0)]                                   # [c, k, d]
            scores = torch.einsum("chd,ckd->chk", q[bi, start:start + chunk].double(), keys) * softmax_scale
            scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
            full = torch.cat((scores, sink.view(1, h, 1).expand(scores.shape[0], h, 1)), -1)
            p = torch.softmax(full, -1)[..., :-1]
            out[bi, start:start + chunk] = torch.einsum("chk,ckd->chd", p, keys).to(q.dtype)
    return out


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult: int = 4, sinkhorn_iters: int = 20, eps: float = 1e-6):
    b, s, _ = mixes.shape
    hc = hc_mult
    x = mixes.double().view(b * s, -1)
    scale, base = hc_scale.double(), hc_base.double()
    pre = torch.sigmoid(x[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(x[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (x[:, 2 * hc:] * scale[2] + base[2 * hc:]).view(-1, hc, hc)
    comb = torch.softmax(comb, -1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    f32 = torch.float32
    return pre.to(f32).view(b, s, hc), post.to(f32).view(b, s, hc), comb.to(f32).view(b, s, hc, hc)
