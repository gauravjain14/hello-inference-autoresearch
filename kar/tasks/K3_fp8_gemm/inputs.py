"""K3 inputs: (x, x_scale, norm_w, w, s, eps) for one projection call. fp8_in: x arrives already block-32 FP8
(float8_e4m3fn values + UE8M0 scale bytes [m, g, k/32]), as a producer epilogue would emit it.

x BF16 [m, g, k]: what feeds the projection in the engine (`act`):
  "resid"  HC-collapsed residual rows before attn_norm / ffn_norm: per-channel scales 2^U(-2,2), per-row 2^U(0,4)
  "qa"     the Q-A output before q_norm: per-channel scales 2^U(-1,1)
  "attn"   the attention output viewed [m, 8, 4096] for O-A: 0.5 x per-channel 2^U(-1,1)
  "oa"     the O-A output (flattened groups) for O-B: per-channel 2^U(-1.5,1.5)
  "swiglu" the shared expert's clamped SwiGLU output for w2: silu(min(gate, 10)) * clamp(up, -10, 10)
norm_w BF16 [k] ~ U(0.5, 1.5) when `norm`, else an empty BF16 tensor. eps = 1e-20 (config norm_eps).
w e4m3 [g, n, k]: randn x 96 (block amax ~384 of 448, like checkpoint-quantized blocks; a few subnormals); s uint8
[g, ceil(n/32), k/32] UE8M0 bytes: a per-k base (outputs O(1)) +- 3 per block, so block scales span 2^6.

edge: None | "rows": rows 0-5 of every group become: all zeros (norm of zeros: eps keeps it finite), x 2^16 before a
norm (sums of squares overflow FP16) or x 2^8 without one (activation scales above 1; outputs ~300, where an FP8 MMA's
reduced internal precision still sits far inside atol), x 2^-20 (amax under the 1e-4 clamp when there is no norm), one
3000 outlier channel, one all-zero 32-block, and alternate 32-blocks scaled by 2^8 (per-block, not per-row, scales
matter).
"""
import math

import torch

EPS = 1e-20


def _u(gen, shape, lo, hi, device):
    return torch.exp2(torch.rand(shape, generator=gen, device=device) * (hi - lo) + lo)


def _activations(gen, m, g, k, act, device):
    z = torch.randn(m, g, k, generator=gen, device=device)
    if act == "resid":
        return z * _u(gen, (g, k), -2, 2, device) * _u(gen, (m, 1, 1), 0, 4, device)
    if act == "qa":
        return z * _u(gen, (g, k), -1, 1, device)
    if act == "attn":
        return 0.5 * z * _u(gen, (g, k), -1, 1, device)
    if act == "oa":
        return z * _u(gen, (g, k), -1.5, 1.5, device)
    if act == "swiglu":
        gate = 1.5 * z
        up = 1.5 * torch.randn(m, g, k, generator=gen, device=device)
        return torch.nn.functional.silu(gate.clamp(max=10.0)) * up.clamp(-10.0, 10.0)
    raise ValueError(act)


def _edge_rows(x, norm):
    rows = x.shape[0]
    if rows < 6:
        raise ValueError("edge='rows' needs m >= 6")
    x[0] = 0
    x[1] *= 2.0 ** (16 if norm else 8)
    x[2] *= 2.0 ** -20
    x[3, :, 37] = 3000.0
    x[4, :, 64:96] = 0
    x[5] = (x[5].unflatten(-1, (-1, 64)) * torch.tensor([256.0] * 32 + [1.0] * 32, device=x.device)).flatten(-2)
    return x


def make(seed, m, n, k, g=1, norm=False, act="resid", edge=None, fp8_in=False, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = _activations(gen, m, g, k, act, device)
    if edge == "rows":
        x = _edge_rows(x, norm)
    elif edge is not None:
        raise ValueError(edge)
    x = x.bfloat16()
    norm_w = ((torch.rand(k, generator=gen, device=device) + 0.5).bfloat16() if norm
              else torch.empty(0, dtype=torch.bfloat16, device=device))
    w = (torch.randn(g, n, k, generator=gen, device=device) * 96.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    # y_rms ~ x_rms: 96 * 2^base * sqrt(k * E[4^u]) ~ 1 with u uniform on -3..3 (E[4^u] = 12.2)
    base = round(math.log2(1.0 / (96.0 * math.sqrt(k * 12.2))))
    u = torch.randint(-3, 4, (g, (n + 31) // 32, k // 32), generator=gen, device=device)
    s = (127 + base + u).to(torch.uint8)
    x_scale = torch.empty(0, dtype=torch.uint8, device=device)
    if fp8_in:                                       # what a producer epilogue emits: block-32 UE8M0 FP8
        if norm:
            raise ValueError("prequantized inputs have no norm prologue")
        b = x.float().unflatten(-1, (-1, 32))
        e = torch.ceil(torch.log2(b.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0))
        x = (b / torch.exp2(e)).clamp(-448, 448).to(torch.float8_e4m3fn).flatten(-2)
        x_scale = (e[..., 0] + 127).to(torch.uint8)
    return x, x_scale, norm_w, w, s, EPS
