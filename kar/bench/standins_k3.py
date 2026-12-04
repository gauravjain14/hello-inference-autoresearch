"""K3 stand-in: the engine's current sm90 projection path on the K3 task's inputs (x, norm_w, w, s, eps). Runs in the
engine image (torch 2.15, TileLang, quack); used by kar/engine_bench.py as `standins_k3:k3_standin`.

* RMSNorm (when norm_w is non-empty): resin.backend.layers.RMSNorm.forward, which on sm90 is quack's rmsnorm
  (fp32 math, BF16 output), exactly as attn_norm / q_norm / ffn_norm run before their projections today.
* G = 1 (every dense projection): hopper.fp8_block32_linear = the checkpoint's TileLang act_quant (block 32, UE8M0)
  + block-32 fp8_gemm, which is what PreparedLinear.forward does on sm90 (merged weights and concatenated scale rows
  for Q-A+KV and Q-B+index Q-B). The shared expert's w1 | w3 shape runs here as ONE merged GEMM; today's engine runs
  w1 and w3 as two separate PreparedLinear calls (two act_quants of the same input), so the stand-in time for that
  shape is slightly optimistic.
* G = 8 (O-A): HopperOutputProjection: wo_a dequantized to BF16 once per weight set (load time in the engine, outside
  the timed calls; cached here by data_ptr while a strong reference keeps the source alive, so a reused address can
  never hit a stale entry), then act_quant(inplace) + BF16 bmm. The engine quantizes the attention output in place;
  the task's input must not be modified, so the adapter clones it first (one extra M x 32768 BF16 copy). The engine's
  `output.flatten(1)` copy of the transposed bmm result is kept (`.contiguous()`).
"""
from types import SimpleNamespace

import torch

_K3_OA = {}


def _norm(x, norm_w, eps):
    from resin.backend.layers import RMSNorm

    m, g, k = x.shape
    return RMSNorm.forward(SimpleNamespace(weight=norm_w, eps=eps), x.reshape(m * g, k)).view(m, g, k)


def _wo_a(w, s):
    from resin_models_cuda.deepseek_v41.hopper import dequantize_block32

    key = (w.data_ptr(), s.data_ptr(), tuple(w.shape))
    if _K3_OA.get("key") != key:
        g, n, k = w.shape
        weight = dequantize_block32(w.reshape(g * n, k), s.reshape(g * s.shape[1], s.shape[2]).view(torch.float8_e8m0fnu))
        _K3_OA.clear()
        _K3_OA.update(key=key, src=(w, s), weight=weight.reshape(g, n, k).contiguous())
    return _K3_OA["weight"]


def k3_standin(x, x_scale, norm_w, w, s, eps):
    if x.dtype == torch.float8_e4m3fn:   # the stand-in has no FP8-input path: dequantize (exact) and re-quantize
        x = (x.float() * torch.exp2(x_scale.float() - 127).repeat_interleave(32, -1)).bfloat16()
    return _k3_standin(x, norm_w, w, s, eps)


def _k3_standin(x, norm_w, w, s, eps):
    from resin_models_cuda.deepseek_v41.hopper import fp8_block32_linear
    from resin_models_cuda.deepseek_v41.kernels import act_quant

    m, g, k = x.shape
    if norm_w.numel():
        x = _norm(x, norm_w, eps)
    if g == 1:
        out = fp8_block32_linear(x.reshape(m, k), w[0], s[0].view(torch.float8_e8m0fnu))
        return out.view(m, 1, -1)
    weight = _wo_a(w, s)                                            # [g, n, k] BF16, exact
    values = x.reshape(m, g, k).clone()
    if m:
        act_quant(values.view(-1, k), 32, "ue8m0", torch.float8_e8m0fnu, inplace=True)
    return torch.bmm(values.transpose(0, 1), weight.transpose(1, 2)).transpose(0, 1).contiguous()
