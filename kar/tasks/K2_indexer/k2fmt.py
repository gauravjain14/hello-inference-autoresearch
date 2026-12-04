"""DeepSeek-V4.1 indexer formats and the index-query transform, shared by reference.py and inputs.py.

Index-K row (68 B per token), stored in page-wide sections (DeepGEMM's FP4 index ABI, upstream FP4_INDEX_KV_FORMAT):
a page of T tokens (T = 128 // ratio) is T x 64 bytes of packed e2m1 (byte i of a token: element 2i in the low
nibble, 2i+1 in the high nibble; codes 0-7 = 0, .5, 1, 1.5, 2, 3, 4, 6, bit 3 = sign), then T x 4 UE8M0 bytes (one per
32 elements, scale = 2^(byte - 127)).

Index query: q[..., 64:128] gets non-NeoX RoPE (adjacent pairs are complex numbers) with the YaRN table of the
compressed layers, rounded to BF16, then FP4 fake quantization with UE8M0 scales per 32 (inference/kernel.py
fp4_act_quant, inplace). The RoPE rounding is the checkpoint's: torch's complex multiply on CUDA, which is
re = fmaf(x0, cos, -(x1 * sin)), im = fmaf(x0, sin, x1 * cos) (bit-identical to the Blackwell fused transform).
"""
import math

import torch

ROW, HEADS, DIM, ROPE = 68, 32, 128, 64
CAND_BLOCK, CAND_TOPK = 8, 2048                 # CED: candidate block size and candidate blocks per row
SENTINEL = torch.finfo(torch.float32).min        # masked logits (the engine writes -inf; the evaluator needs finite)
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
FP4_AMAX_MIN = 6 * 2.0 ** -126


def yarn_cos_sin(seqlen, dim=64, base=160000.0, factor=16, original=65536, beta_fast=32, beta_slow=1):
    """precompute_freqs_cis (YaRN) of the compressed layers, as the (cos x32 | sin x32) fp32 table the runner keeps."""
    def corr_dim(rot):
        return dim * math.log(original / (rot * 2 * math.pi)) / (2 * math.log(base))
    low = max(math.floor(corr_dim(beta_fast)), 0)
    high = min(math.ceil(corr_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    smooth = 1 - ramp
    freqs = freqs / factor * (1 - smooth) + freqs * smooth
    angles = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return torch.cat((torch.cos(angles), torch.sin(angles)), -1).contiguous()


def fma32(a, b, c):
    """fmaf(a, b, c) on fp32 tensors: one rounding. a * b is exact in fp64 for these operands (a holds BF16 values),
    so the fp64 sum rounded once to fp32 is the fused result."""
    return (a.double() * b.double() + c.double()).float()


def rope_q(q, positions, cos_sin, form="checkpoint"):
    """q [rows, heads, 128] BF16 -> BF16 with q[..., 64:] rotated. form: "checkpoint" (the task's rule: fused
    multiply-add as above), "unfused" (Resin's hopper.rope_tail: two rounded products, then a rounded add/sub),
    "fma_alt" (fmaf(-x1, sin, x0 * cos)): the last two only for tests."""
    table = cos_sin.index_select(0, positions.long())
    cos, sin = table[:, None, :32], table[:, None, 32:]
    pairs = q[..., ROPE:].float().unflatten(-1, (32, 2))
    x0, x1 = pairs[..., 0], pairs[..., 1]
    if form == "checkpoint":
        re, im = fma32(x0, cos, -(x1 * sin)), fma32(x0, sin, x1 * cos)
    elif form == "unfused":
        re, im = x0 * cos - x1 * sin, x0 * sin + x1 * cos
    elif form == "fma_alt":
        re, im = fma32(-x1, sin, x0 * cos), fma32(x1, cos, x0 * sin)
    else:
        raise ValueError(form)
    out = q.clone()
    out[..., ROPE:] = torch.stack((re, im), -1).flatten(-2).to(torch.bfloat16)
    return out


def e2m1_rne(v):
    """Round fp32 values in [-6, 6] to the e2m1 grid, ties to even code (the hardware/TileLang FP4 cast)."""
    a = v.abs()
    r = torch.where(a < 2, torch.round(a * 2) / 2, torch.where(a < 4, torch.round(a), torch.round(a / 2) * 2))
    return torch.copysign(r, v)


def ue8m0_scale(amax):
    """2^ceil(log2(amax * (1/6))) from fp32 amax (fp4_act_quant's fast_round_scale), as fp32."""
    t = amax.clamp_min(FP4_AMAX_MIN) * (1.0 / 6.0)          # fp32 tensor x scalar: the product rounds in fp32
    bits = t.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).int()
    return ((exp + 127) << 23).view(torch.float32), exp


def fp4_fake_quant(x):
    """fp4_act_quant(x, 32, inplace=True) on BF16 x [..., 128]: per 32 values, s = UE8M0 round-up of amax / 6,
    x -> e2m1(x / s) * s. Returns fp32 holding the (BF16-exact) quantized values."""
    xf = x.float().unflatten(-1, (-1, 32))
    s, _ = ue8m0_scale(xf.abs().amax(-1, keepdim=True))
    return (e2m1_rne((xf / s).clamp(-6, 6)) * s).flatten(-2)


def index_query(q, positions, cos_sin, form="checkpoint"):
    """The model's index query: RoPE -> BF16 -> FP4 fake quant. fp32 [rows, heads, 128], exact values."""
    return fp4_fake_quant(rope_q(q, positions, cos_sin, form))


def quant_index_rows(k):
    """fp32 keys [n, 128] -> (codes [n, 64] uint8 packed e2m1, exps [n, 4] uint8 UE8M0), as the index-K store."""
    blocks = k.float().unflatten(-1, (4, 32))
    s, exp = ue8m0_scale(blocks.abs().amax(-1, keepdim=True))
    v = e2m1_rne((blocks / s).clamp(-6, 6)).flatten(-2)
    grid = torch.tensor(E2M1, device=k.device)
    mag = (v.abs()[..., None] - grid).abs().argmin(-1)
    code = (mag + 8 * (v < 0).long()).reshape(-1, 64, 2)
    packed = (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8)
    return packed, (exp[..., 0] + 127).to(torch.uint8)


def pow2(exponent, dtype):
    """2^exponent for integer tensors, built from the bits (exact; fp32 gives inf for exponent 128)."""
    if dtype == torch.float64:
        return ((exponent.long() + 1023) << 52).view(torch.float64)
    return ((exponent.int() + 127) << 23).view(torch.float32)


def e2m1_value(code, dtype):
    """e2m1 code (bit 3 = sign) -> value, by arithmetic as the Triton stand-in does (no device tables)."""
    m = (code & 7).to(dtype)
    v = torch.where(m < 4, m * 0.5, torch.where(m < 6, m - 2, (m - 4) * 2))
    return torch.where(code >= 8, -v, v)


def dequant_keys(cache, pages, slots, dtype):
    """Keys of tokens (pages[i], slots[i]) from a [P, T, 1, 68] uint8 page view (any page stride) -> [n, 128]."""
    tokens = cache.shape[1]
    flat = cache.reshape(cache.shape[0], tokens * ROW)                  # a view: each page's T*68 bytes are contiguous
    p, s = pages.long()[:, None], slots.long()[:, None]
    values = flat[p, s * 64 + torch.arange(64, device=flat.device)].long()
    exps = flat[p, tokens * 64 + s * 4 + torch.arange(4, device=flat.device)].long()
    vals = torch.stack((e2m1_value(values & 15, dtype), e2m1_value(values >> 4, dtype)), -1).flatten(1)
    return vals * pow2(exps - 127, dtype).repeat_interleave(32, 1)
