"""DeepSeek-V4.1 native cache-row formats and RoPE, as the checkpoint (inference/model.py, inference/kernel.py) and
Resin's runner define them. Shared by reference.py and inputs.py.

FP8 SWA row (528 B):        512 x e4m3 values, then 16 x UE8M0 exponent bytes (one per 32 values; scale = 2^(e-127)).
FP4 compressed row (288 B): 256 bytes of packed e2m1 (low nibble = even element), then 32 x e4m3 scales (one per 16).
RoPE: non-NeoX (adjacent pairs are complex numbers) on the last 64 of 512 features; cos_sin[pos] = (cos x32 | sin x32).
"""
import math

import torch

FP8_ROW, FP4_ROW, DIM, ROPE = 528, 288, 512, 64
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def dequant_rows(rows_u8, dtype=torch.float32):
    """[n, 528] or [n, 288] uint8 -> [n, 512] values (exact in fp32/fp64)."""
    if rows_u8.shape[-1] == FP8_ROW:
        values = rows_u8[:, :DIM].contiguous().view(torch.float8_e4m3fn).to(dtype)
        exps = rows_u8[:, DIM:FP8_ROW].to(torch.int32)
        return values * torch.exp2((exps - 127).to(dtype)).repeat_interleave(32, 1)
    raw = rows_u8[:, :256].long()
    values = torch.stack((e2m1_decode(raw & 15, dtype), e2m1_decode((raw >> 4) & 15, dtype)), -1).flatten(1)
    scales = rows_u8[:, 256:FP4_ROW].contiguous().view(torch.float8_e4m3fn).to(dtype)
    return values * scales.repeat_interleave(16, 1)


def e2m1_decode(code, dtype):
    """4-bit e2m1 codes (bit 3 = sign; magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6) -> values, with device-side arithmetic only
    (no host table: the reference must be capturable in a CUDA graph)."""
    m = (code & 7).to(dtype)
    mag = torch.where(m < 4, m * 0.5, torch.where(m < 6, m - 2, (m - 4) * 2))
    return torch.where((code & 8) != 0, -mag, mag)


def gather_rows(cache, idx):
    """cache: [pages, tokens, 1, row_bytes] uint8 (any page stride); idx: int, -1 = invalid -> [..., row_bytes] uint8
    rows (zeros where invalid)."""
    tokens = cache.shape[1]
    flat = idx.reshape(-1).long()
    safe = flat.clamp_min(0)
    rows = cache[safe // tokens, safe % tokens, 0]
    rows = torch.where((flat >= 0)[:, None], rows, torch.zeros_like(rows))
    return rows.reshape(*idx.shape, cache.shape[-1])


def rope(x, positions, cos_sin, inverse=False):
    """Rotate x[..., -64:] (x [rows, heads, 512], any float dtype) in x's dtype's working precision (fp32 for bf16
    inputs, fp64 for fp64 inputs); returns a new tensor of x's dtype."""
    work = torch.float64 if x.dtype == torch.float64 else torch.float32
    table = cos_sin.index_select(0, positions.long()).to(work)
    cos, sin = table[:, None, :32], table[:, None, 32:]
    if inverse:
        sin = -sin
    out = x.clone()
    pairs = x[..., -ROPE:].to(work).unflatten(-1, (32, 2))
    re, im = pairs[..., 0], pairs[..., 1]
    out[..., -ROPE:] = torch.stack((re * cos - im * sin, re * sin + im * cos), -1).flatten(-2).to(x.dtype)
    return out


def yarn_cos_sin(seqlen, dim=64, base=160000.0, factor=16, original=65536, beta_fast=32, beta_slow=1):
    """precompute_freqs_cis of inference/model.py (YaRN), as the (cos | sin) fp32 table the runner keeps."""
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


def quant_fp8_rows(values):
    """BF16/fp32 [n, 512] -> [n, 528] uint8 FP8 rows (the runner's act_quant block 32, UE8M0, round_scale)."""
    blocks = values.float().reshape(-1, 16, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    exp = torch.ceil(torch.log2(amax / 448.0))
    q = (blocks / torch.exp2(exp)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return torch.cat((q.reshape(-1, 512).view(torch.uint8), (exp[..., 0] + 127).to(torch.uint8)), -1)


def quant_fp4_rows(values):
    """BF16/fp32 [n, 512] -> [n, 288] uint8 FP4 rows (e2m1 codes, E4M3 scale per 16 = amax/6)."""
    blocks = values.float().reshape(-1, 32, 16)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-6)
    scale = (amax / 6.0).to(torch.float8_e4m3fn).float()
    scaled = (blocks / scale).clamp(-6, 6)
    grid = torch.tensor(E2M1, device=values.device)
    code = (scaled.abs()[..., None] - grid).abs().argmin(-1)
    code = code + 8 * (scaled < 0).long() * (code > 0).long()
    code = code.reshape(-1, 256, 2)
    packed = (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8)
    return torch.cat((packed, scale[..., 0].to(torch.float8_e4m3fn).view(torch.uint8)), -1)
