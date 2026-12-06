"""Baseline: the engine's current decode chain for one GDN layer, as Resin runs it before this lane
(qwen4/model.py Qwen4GatedDeltaNet state_pool branch): four separate BF16 projections (qkv, a, b, z), the Triton
conv-step kernel and the Triton recurrence kernel of qwen3_5/gdn_decode.py (copied here; they read the source state
and write the destination, here the state slices of the packed output, as the engine writes its arena slots), the
torch Qwen4GatedRMSNorm (about ten elementwise launches) and out_proj: 16+ launches per layer."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from reference import C0, PACKED, S0

H, HV, K, V, CONV, Z = 16, 32, 128, 128, 8192, 4096
EPS = 1e-6


@triton.jit
def _conv_kernel(x, weight, src_states, dst_states, dst_row, out, C: tl.constexpr, W: tl.constexpr,
                 BC: tl.constexpr):
    i_c = tl.program_id(0)
    i_n = tl.program_id(1)
    o_c = i_c * BC + tl.arange(0, BC)
    valid = o_c < C
    base = i_n.to(tl.int64) * C * (W - 1) + o_c * (W - 1)
    dst = dst_states + i_n.to(tl.int64) * dst_row + o_c * (W - 1)
    b_x = tl.load(x + i_n.to(tl.int64) * C + o_c, valid, other=0)
    s0 = tl.load(src_states + base, valid, other=0)
    s1 = tl.load(src_states + base + 1, valid, other=0)
    s2 = tl.load(src_states + base + 2, valid, other=0)
    acc = s0.to(tl.float32) * tl.load(weight + o_c * W, valid, other=0).to(tl.float32)
    acc += s1.to(tl.float32) * tl.load(weight + o_c * W + 1, valid, other=0).to(tl.float32)
    acc += s2.to(tl.float32) * tl.load(weight + o_c * W + 2, valid, other=0).to(tl.float32)
    acc += b_x.to(tl.float32) * tl.load(weight + o_c * W + 3, valid, other=0).to(tl.float32)
    tl.store(dst, s1.to(tl.float32), valid)
    tl.store(dst + 1, s2.to(tl.float32), valid)
    tl.store(dst + 2, b_x.to(tl.float32), valid)
    acc = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(out + i_n.to(tl.int64) * C + o_c, (acc * tl.sigmoid(acc)).to(out.dtype.element_ty), valid)


@triton.jit
def _gdn_kernel(mixed, a, b, A_log, dt_bias, src_states, dst_states, dst_row, out, scale,
                H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr):
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    head = i_nh.to(tl.int64) * K * V
    tile = o_k[:, None] * V + o_v[None, :]
    b_h = tl.load(src_states + head + tile)
    A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    bias = tl.load(dt_bias + i_hv).to(tl.float32)
    row = mixed + i_n.to(tl.int64) * (2 * H * K + HV * V)
    b_q = tl.load(row + i_h * K + o_k).to(tl.float32)
    b_k = tl.load(row + H * K + i_h * K + o_k).to(tl.float32)
    b_v = tl.load(row + 2 * H * K + i_hv * V + o_v).to(tl.float32)
    b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
    b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    b_beta = tl.sigmoid(tl.load(b + i_nh).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    x = tl.load(a + i_nh).to(tl.float32) + bias
    b_g = A * tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    b_h *= tl.exp(b_g)
    b_v = (b_v - tl.sum(b_h * b_k[:, None], 0)) * b_beta
    b_h += b_k[:, None] * b_v[None, :]
    b_o = tl.sum(b_h * b_q[:, None], 0)
    tl.store(out + i_nh.to(tl.int64) * V + o_v, b_o.to(out.dtype.element_ty))
    tl.store(dst_states + i_n.to(tl.int64) * dst_row + i_hv * K * V + tile, b_h)


def _gated_norm(core, gate, weight):
    hidden = core.float()
    hidden = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + EPS)
    hidden = weight * hidden.to(core.dtype)
    return (hidden * torch.sigmoid(gate.float())).to(core.dtype)


def kernel_fn(x, w_in, conv_w, A_log, dt_bias, norm_w, w_out, state, conv_state):
    B = x.shape[0]
    packed = torch.empty(B, PACKED, dtype=torch.float32, device=x.device)
    w_qkv, w_z, w_a, w_b = w_in.split([CONV, Z, HV, HV])
    qkv = F.linear(x, w_qkv)
    mixed = torch.empty_like(qkv)
    _conv_kernel[(triton.cdiv(CONV, 1024), B)](qkv, conv_w, conv_state, packed[:, C0:], PACKED, mixed,
                                               C=CONV, W=4, BC=1024, num_warps=4)
    a = F.linear(x, w_a)
    b = F.linear(x, w_b)
    core = torch.empty(B, HV, V, dtype=x.dtype, device=x.device)
    _gdn_kernel[(V // 32, B * HV)](mixed, a, b, A_log, dt_bias, state, packed[:, S0:], PACKED, core, K ** -0.5,
                                   H=H, HV=HV, K=K, V=V, BV=32, num_warps=4)
    gate = F.linear(x, w_z).reshape(B * HV, V)
    core = _gated_norm(core.reshape(B * HV, V), gate, norm_w).reshape(B, HV * V)
    packed[:, :C0] = F.linear(core, w_out)
    return packed
