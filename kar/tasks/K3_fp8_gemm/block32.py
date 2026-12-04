"""DeepSeek-V4.1 block-32 FP8 formats, written out exactly (shared by reference.py and inputs.py).

* Weights: e4m3 [G, N, K] with one UE8M0 byte per 32 x 32 block, scale = 2^(byte - 127), stored as uint8
  [G, ceil(N/32), K/32] (torch 2.5 has no float8_e8m0fnu; the engine's e8m0 tensors have the same bytes).
* Activations: per row, per 32 consecutive K values, scale = 2^ceil(log2(max(amax, 1e-4) / 448)) and values rounded
  to e4m3 (round to nearest even). This is the checkpoint's `act_quant(x, 32, "ue8m0")` (inference/kernel.py: amax
  clamp 1e-4, round_scale via exponent bits) and Resin's `hopper.fake_quant_fp8_block32`.

Every power of two here is built from exponent bits (no log2/exp2 rounding), so fp32 and fp64 results are exact.
"""
import torch

BLOCK = 32
E4M3_MAX = 448.0
AMAX_FLOOR = 1e-4


def pow2(e, dtype):
    """2^e for an integer tensor e inside the normal range of dtype (fp32: -126..127, fp64: -1022..1023)."""
    if dtype == torch.float32:
        return ((e.to(torch.int32) + 127) << 23).view(torch.float32)
    if dtype == torch.float64:
        return ((e.to(torch.int64) + 1023) << 52).view(torch.float64)
    raise TypeError(dtype)


def ceil_pow2(v):
    """2^ceil(log2(v)) for v > 0, exact (frexp: v = m * 2^e with 0.5 <= m < 1)."""
    m, e = torch.frexp(v)
    return pow2(torch.where(m == 0.5, e - 1, e), v.dtype)


def round_e4m3(t):
    """Round to the nearest e4m3fn value (ties to even), exactly, in t's dtype. |t| <= 448 by construction."""
    if t.dtype == torch.float32:
        return t.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()   # the engine's cast (RNE)
    _, e = torch.frexp(t.abs())                                              # floor(log2|t|) = e - 1
    ulp = pow2(torch.clamp(e - 1, min=-6) - 3, t.dtype)                      # 3 mantissa bits; subnormal step 2^-9
    return (torch.round(t / ulp) * ulp).clamp(-E4M3_MAX, E4M3_MAX)           # torch.round: half to even


def round_bf16(t):
    """Round to the nearest BF16 value (ties to even), exactly, keeping t's dtype (fp64 is rounded in one step, not
    through fp32). Finite values inside the BF16 normal range."""
    if t.dtype == torch.float32:
        return t.bfloat16().float()
    _, e = torch.frexp(t.abs())
    ulp = pow2(torch.clamp(e - 1, min=-126) - 7, t.dtype)                    # 8 significant bits
    return torch.round(t / ulp) * ulp


def act_quant(v):
    """Block-32 UE8M0 FP8 fake quantization along the last dim (K % 32 == 0). v: fp32 or fp64; same dtype out."""
    b = v.unflatten(-1, (-1, BLOCK))
    scale = ceil_pow2(b.abs().amax(-1, keepdim=True).clamp_min(AMAX_FLOOR) / E4M3_MAX)
    return (round_e4m3(b / scale) * scale).flatten(-2)


def scale_values(s, dtype):
    """UE8M0 bytes -> 2^(byte - 127) (bytes 1..254)."""
    return pow2(s.to(torch.int32) - 127, dtype)


def dequant_weight(w, s, dtype):
    """e4m3 [G, N, K] + UE8M0 bytes [G, ceil(N/32), K/32] -> dtype [G, N, K] (exact in fp32 and BF16)."""
    n = w.shape[1]
    f = scale_values(s, dtype).repeat_interleave(BLOCK, 1)[:, :n].repeat_interleave(BLOCK, 2)
    return w.to(dtype) * f
