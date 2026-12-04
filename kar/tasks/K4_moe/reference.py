"""K4: one EP4 rank's routed experts of a DeepSeek-V4.1-Flash MoE layer, checkpoint numerics (inference/model.py
MoE/Expert with FP4 experts), as Resin's RoutedExperts.local computes them for the rows the EP all-to-all delivers.

out[r] = sum over k with start <= idx[r,k] < start + 96 of  w[r,k] * Expert_{idx[r,k]}(x[r])     (fp32 [R, 5120])

Expert e (packed FP4 e2m1 weights, low nibble = even element, UE8M0 scale byte per 32 inputs of each row):
  xq  = MXFP8(x)                 block-32 along the 5120 inputs, UE8M0 power-of-two scale, e4m3 values (BF16 result)
  h   = xq @ W13[e]^T            W13 rows = [up (2304) | gate (2304)], fp32 accumulation, rounded to BF16
  a   = silu(min(gate, 10)) * clamp(up, -10, 10) * w[r,k]      fp32, rounded to BF16
  aq  = MXFP8(a)                 block-32 along the 2304 intermediates
  y   = aq @ W2[e]^T             fp32 accumulation, rounded to BF16, summed over the row's local experts in fp32

Expert tensor parallelism (ETP4): every GPU holds the same column slice of every expert's intermediate (W13 rows
[up slice | gate slice], W2 columns = that slice; the slice is a multiple of 32 so MXFP8 blocks stay local). The
kernel then returns this GPU's partial sum over its slice; the engine reduces partials across GPUs in fp32. A partial
y is not rounded to BF16 (the checkpoint rounds whole expert outputs).
"""
import torch

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
INTER, DIM, LIMIT = 2304, 5120, 10.0


def mxfp8(x, work=torch.float32):
    """Block-32 UE8M0 FP8 fake quantization (the runner's act_quant, round_scale=True); returns x's dtype (or work)."""
    blocks = x.to(work).reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (blocks / scale).clamp(-448, 448).float().to(torch.float8_e4m3fn).to(work)
    return (q * scale).reshape(x.shape)


def e2m1_decode(code, dtype):
    """4-bit e2m1 codes (bit 3 = sign) -> values, device-side arithmetic only (CUDA-graph capturable)."""
    m = (code & 7).to(dtype)
    mag = torch.where(m < 4, m * 0.5, torch.where(m < 6, m - 2, (m - 4) * 2))
    return torch.where((code & 8) != 0, -mag, mag)


def dequant_fp4(packed, scale, work=torch.float32):
    raw = packed.long()
    values = torch.stack((e2m1_decode(raw & 15, work), e2m1_decode((raw >> 4) & 15, work)), -1).flatten(-2)
    return values * torch.exp2(scale.to(work) - 127).repeat_interleave(32, -1)


def _moe(x, idx, w, w13, s13, w2, s2, start, work):
    exact = work == torch.float64
    inter = w13.shape[1] // 2          # 2304 (EP: whole experts) or an expert-TP shard (576 per GPU under ETP4)
    whole = inter == INTER             # a shard's partial output is not rounded: the checkpoint rounds whole experts
    xq = mxfp8(x.bfloat16()).bfloat16().to(work)
    out = torch.zeros(x.shape[0], DIM, dtype=work, device=x.device)
    local = w13.shape[0]
    for e in range(local):
        rows, slot = torch.where(idx == e + start)
        if not rows.numel():
            continue
        h = xq[rows] @ dequant_fp4(w13[e], s13[e], work).T
        if not exact:
            h = h.bfloat16().to(work)
        up, gate = h[:, :inter].clamp(-LIMIT, LIMIT), h[:, inter:].clamp(max=LIMIT)
        a = torch.nn.functional.silu(gate) * up * w[rows, slot].to(work)[:, None]
        if not exact:
            a = a.bfloat16()
        aq = mxfp8(a, work)
        y = aq.to(work) @ dequant_fp4(w2[e], s2[e], work).T
        if not exact and whole:
            y = y.bfloat16().to(work)
        out.index_add_(0, rows, y)
    return out


def _moe_capturable(x, idx, w, w13, s13, w2, s2, start):
    """The same fp32 math as _moe with static shapes only, so the reference (and the baseline) run inside a CUDA graph:
    routes are sorted by expert on the device, and each expert takes a fixed-size window of that order (padded rows
    contribute 0). The window bound depends only on shapes; if any expert had more routes than it (never on these
    inputs), the whole output becomes NaN instead of being silently wrong."""
    rows_n, k = idx.shape
    local = w13.shape[0]
    inter = w13.shape[1] // 2
    whole = inter == INTER
    n = rows_n * k
    xq = mxfp8(x.bfloat16()).bfloat16().float()
    loc = idx.long() - start
    key = torch.where((loc >= 0) & (loc < local), loc, local).flatten()
    order = torch.argsort(key, stable=True)
    counts = torch.zeros(local + 1, dtype=torch.long, device=x.device).scatter_add_(0, key, torch.ones_like(key))
    offsets = torch.cumsum(counts, 0) - counts
    bound = min(n, 4 * -(-n // local) + 32)
    lane = torch.arange(bound, device=x.device)
    out = torch.zeros(rows_n, DIM, dtype=torch.float32, device=x.device)
    for e in range(local):
        live = lane < counts[e]
        route = order[(offsets[e] + lane).clamp(max=n - 1)]
        rows, slot = route // k, route % k
        h = (xq[rows] @ dequant_fp4(w13[e], s13[e]).T).bfloat16().float()
        up, gate = h[:, :inter].clamp(-LIMIT, LIMIT), h[:, inter:].clamp(max=LIMIT)
        a = (torch.nn.functional.silu(gate) * up * w[rows, slot].float()[:, None]).bfloat16()
        y = mxfp8(a).float() @ dequant_fp4(w2[e], s2[e]).T
        if whole:
            y = y.bfloat16().float()
        out.index_add_(0, rows, torch.where(live[:, None], y, 0.0))
    overflow = (counts[:local] > bound).any()
    return torch.where(overflow, torch.full_like(out, float("nan")), out)


def reference(x, idx, w, w13, s13, w2, s2, start):
    return _moe_capturable(x, idx, w, w13, s13, w2, s2, start)


def exact(x, idx, w, w13, s13, w2, s2, start):
    return _moe(x, idx, w, w13, s13, w2, s2, start, torch.float64)
