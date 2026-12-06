"""Known-good: the lane's engine kernels (engine/resin/models/cuda/resin_models_cuda/qwen4/gdn_fused.py, copied with
the PDL constexpr removed): one merged BF16 GEMM, the conv-step kernel, the recurrence + gated RMSNorm kernel (one
program per (row, value head) over the whole FP32 [K, V] state), out_proj. The arena addressing is kept: states are
addressed as base + per-row element offset, with the destination given as an offset from the source base."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

H, HV, K, V, CONV, Z = 16, 32, 128, 128, 8192, 4096
EPS = 1e-6


@triton.jit
def _conv_kernel(proj, proj_stride, weight, states, source, destination, layer_offset, out,
                 C: tl.constexpr, W: tl.constexpr, BC: tl.constexpr):
    i_c = tl.program_id(0)
    i_n = tl.program_id(1)
    o_c = i_c * BC + tl.arange(0, BC)
    valid = o_c < C
    src = states + tl.load(source + i_n) + layer_offset + o_c * (W - 1)
    dst = states + tl.load(destination + i_n) + layer_offset + o_c * (W - 1)
    b_x = tl.load(proj + i_n.to(tl.int64) * proj_stride + o_c, valid, other=0)
    s0 = tl.load(src, valid, other=0)
    s1 = tl.load(src + 1, valid, other=0)
    s2 = tl.load(src + 2, valid, other=0)
    acc = s0.to(tl.float32) * tl.load(weight + o_c * W, valid, other=0).to(tl.float32)
    acc += s1.to(tl.float32) * tl.load(weight + o_c * W + 1, valid, other=0).to(tl.float32)
    acc += s2.to(tl.float32) * tl.load(weight + o_c * W + 2, valid, other=0).to(tl.float32)
    acc += b_x.to(tl.float32) * tl.load(weight + o_c * W + 3, valid, other=0).to(tl.float32)
    tl.debug_barrier()
    tl.store(dst, s1, valid)
    tl.store(dst + 1, s2, valid)
    tl.store(dst + 2, b_x, valid)
    acc = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(out + i_n.to(tl.int64) * C + o_c, (acc * tl.sigmoid(acc)).to(out.dtype.element_ty), valid)


@triton.jit
def _recurrence_norm_kernel(mixed, proj, proj_stride, A_log, dt_bias, norm_weight, states, source, destination,
                            layer_offset, out, scale, eps, Z_OFF: tl.constexpr, A_OFF: tl.constexpr,
                            B_OFF: tl.constexpr, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
                            V: tl.constexpr):
    i_nh = tl.program_id(0)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    head = i_hv * K * V
    tile = o_k[:, None] * V + o_v[None, :]
    src = tl.load(source + i_n) + layer_offset + head
    dst = tl.load(destination + i_n) + layer_offset + head
    b_h = tl.load(states + src + tile)
    row = mixed + i_n.to(tl.int64) * (2 * H * K + HV * V)
    b_q = tl.load(row + i_h * K + o_k).to(tl.float32)
    b_k = tl.load(row + H * K + i_h * K + o_k).to(tl.float32)
    b_v = tl.load(row + 2 * H * K + i_hv * V + o_v).to(tl.float32)
    b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
    b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    prow = proj + i_n.to(tl.int64) * proj_stride
    b_beta = tl.sigmoid(tl.load(prow + B_OFF + i_hv).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    x = tl.load(prow + A_OFF + i_hv).to(tl.float32) + tl.load(dt_bias + i_hv).to(tl.float32)
    A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    b_g = A * tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    b_h *= tl.exp(b_g)
    b_v = (b_v - tl.sum(b_h * b_k[:, None], 0)) * b_beta
    b_h += b_k[:, None] * b_v[None, :]
    tl.store(states + dst + tile, b_h)
    b_o = tl.sum(b_h * b_q[:, None], 0).to(tl.bfloat16).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(b_o * b_o) / V + eps)
    normed = (b_o * rstd).to(tl.bfloat16).to(tl.float32)
    normed = (tl.load(norm_weight + o_v).to(tl.float32) * normed).to(tl.bfloat16).to(tl.float32)
    gate = tl.load(prow + Z_OFF + i_hv * V + o_v).to(tl.float32)
    tl.store(out + (i_n.to(tl.int64) * HV + i_hv) * V + o_v, (normed * tl.sigmoid(gate)).to(out.dtype.element_ty))


def _offsets(src, dst, per_row):
    """Element offsets of each row's source and destination from the source base (as the engine's arena slots)."""
    rows = src.shape[0]
    delta = (dst.data_ptr() - src.data_ptr()) // src.element_size()
    base = torch.arange(rows, device=src.device, dtype=torch.int64) * per_row
    return base, base + delta


def kernel_fn(x, w_in, conv_w, A_log, dt_bias, norm_w, w_out, state, conv_state):
    B = x.shape[0]
    proj = F.linear(x, w_in)
    new_conv = torch.empty_like(conv_state)
    new_state = torch.empty_like(state)
    mixed = torch.empty(B, CONV, dtype=x.dtype, device=x.device)
    c_src, c_dst = _offsets(conv_state, new_conv, CONV * 3)
    _conv_kernel[(triton.cdiv(CONV, 1024), B)](proj, proj.stride(0), conv_w, conv_state, c_src, c_dst, 0, mixed,
                                               C=CONV, W=4, BC=1024, num_warps=4)
    s_src, s_dst = _offsets(state, new_state, HV * K * V)
    core = torch.empty(B, HV * V, dtype=x.dtype, device=x.device)
    _recurrence_norm_kernel[(B * HV,)](mixed, proj, proj.stride(0), A_log, dt_bias, norm_w, state, s_src, s_dst, 0,
                                       core, K ** -0.5, EPS, Z_OFF=CONV, A_OFF=CONV + Z, B_OFF=CONV + Z + HV,
                                       H=H, HV=HV, K=K, V=V, num_warps=8)
    return F.linear(core, w_out), new_state, new_conv
