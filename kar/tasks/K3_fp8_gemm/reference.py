"""K3: DeepSeek-V4.1 block-32 FP8 projection with optional RMSNorm prologue (dense G = 1, grouped O-A G = 8).

out[m, g, :] = Q(N(x[m, g, :])) @ W[g]^T

* x BF16 [M, G, K], or already block-32 FP8 (float8_e4m3fn [M, G, K] with x_scale uint8 [M, G, K/32] UE8M0) when the
  producer's epilogue quantized it (O-A output -> O-B, attention output -> O-A, SwiGLU -> w2); x_scale is an empty
  uint8 tensor for BF16 x; norm_w BF16 [K] (RMSNorm weight) or an empty tensor (no norm); w e4m3 [G, N, K];
  s uint8 [G, ceil(N/32), K/32] UE8M0 block scales; eps float (the checkpoint's norm_eps = 1e-20).
* N(x) = x * rsqrt(mean(x^2) + eps) * norm_w over the K values of a row, fp32, rounded to BF16: Resin's RMSNorm on
  sm90 (quack rmsnorm: fp32 x * rstd, times the BF16 weight in fp32, BF16 out) and the checkpoint's RMSNorm, whose
  BF16 output is what its Linear quantizes. Without a norm, N(x) = x.
* Q = block-32 UE8M0 FP8 fake quantization of N(x) (the checkpoint's act_quant, block32.py).
* W[g] = e4m3 * 2^(s - 127) per 32 x 32 block, exactly.
* GEMM in fp32 (TF32 off, torch's default), output rounded to BF16 [M, G, N].

This is what the Hopper stand-in computes (quack RMSNorm, then TileLang act_quant + block-32 fp8_gemm with per-32
FP32 promotion for G = 1; act_quant + BF16 bmm on the exactly dequantized wo_a for G = 8).

exact(): the same definition in fp64. The model's own roundings stay: the norm output is rounded to BF16 (exactly, from
the fp64 value) and quantized to block-32 FP8; the GEMM and the output are not rounded. One refinement: an fp32 norm
(any reduction order, any rsqrt) lands within ~2^-20 of the fp64 value, so where a BF16 rounding boundary whose two
sides quantize to different e4m3 values lies that close, the FP8 value is decided by fp32 noise. Within a window of
FP32_SLACK = 2^-16 relative (16x headroom; ~4 activations in 10,000 fall in it) exact takes the midpoint of the two
e4m3 values, so every correct implementation (this reference included) is half a step off there instead of 0 or a
full step at random: the error-ratio test then compares precision, not luck.
"""
import torch

from block32 import BLOCK, AMAX_FLOOR, E4M3_MAX, act_quant, ceil_pow2, dequant_weight, round_bf16, round_e4m3, scale_values

FP32_SLACK = 2.0 ** -16


def _quant_norm_exact(t):
    """Block-32 FP8 quantization of the BF16-rounded fp64 norm output t, midpoint where fp32 noise decides."""
    blocks = [round_bf16(u).unflatten(-1, (-1, BLOCK)) for u in (t, t * (1 - FP32_SLACK), t * (1 + FP32_SLACK))]
    scale = ceil_pow2(blocks[0].abs().amax(-1, keepdim=True).clamp_min(AMAX_FLOOR) / E4M3_MAX)
    q, lo, hi = (round_e4m3(b / scale) for b in blocks)
    return (torch.where(lo == hi, q, (lo + hi) / 2) * scale).flatten(-2)


def _project(x, x_scale, norm_w, w, s, eps, work):
    if x.dtype == torch.float8_e4m3fn:                                   # prequantized by the producer's epilogue
        q = x.to(work) * scale_values(x_scale, work).repeat_interleave(BLOCK, -1)
        wd = dequant_weight(w, s, work)
        return torch.bmm(q.transpose(0, 1), wd.transpose(1, 2)).transpose(0, 1)
    v = x.to(work)
    if norm_w.numel():
        rstd = torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)
        v = v * rstd * norm_w.to(work)
        q = act_quant(round_bf16(v)) if work == torch.float32 else _quant_norm_exact(v)
    else:
        q = act_quant(v)                                                 # [M, G, K]
    wd = dequant_weight(w, s, work)                                      # [G, N, K]
    return torch.bmm(q.transpose(0, 1), wd.transpose(1, 2)).transpose(0, 1)


def reference(x, x_scale, norm_w, w, s, eps):
    return _project(x, x_scale, norm_w, w, s, eps, torch.float32).bfloat16().contiguous()


def exact(x, x_scale, norm_w, w, s, eps):
    return _project(x, x_scale, norm_w, w, s, eps, torch.float64).contiguous()
