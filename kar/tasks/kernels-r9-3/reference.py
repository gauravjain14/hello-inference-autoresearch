"""Qwen4 GDN decode layer (one token per row), the engine's current op, functional on the states.

Engine source (Resin, this branch): resin_models_cuda/qwen4/model.py Qwen4GatedDeltaNet.forward (state_pool branch)
-> qwen3_5/gdn_decode.py conv_decode + gdn_decode -> Qwen4GatedRMSNorm -> out_proj. Same math and rounding points:

  proj  = x @ w_in.T  (BF16 GEMM, FP32 accumulate, BF16 out), w_in = [w_qkv (8192) | w_z (4096) | w_a (32) | w_b (32)]
  conv  = silu(bf16(sum_j window_j * conv_w_j))       window = [conv_state (3 taps) | proj_qkv], FP32 sum
  q, k  = L2-normalized per key head (eps 1e-6 inside the sqrt), q *= 128**-0.5; 2 value heads share a key head
  beta  = bf16(sigmoid(b)); g = -exp(A_log) * softplus(a + dt_bias)  (FP32)
  S     = S * exp(g); v' = (v - S^T k) * beta; S += k v'^T; o = bf16(S^T q)   (FP32 state [K, V] per value head)
  core  = bf16(w_norm * bf16(o * rsqrt(mean(o^2) + 1e-6))) * sigmoid(z) -> bf16
  y     = core @ w_out.T  (BF16 GEMM, FP32 accumulate, BF16 out)

Returns ONE packed FP32 tensor [B, 550912] per call (kar's generic canaries take a single output):
  [:, 0:2048]        y (BF16 values, exact in FP32)
  [:, 2048:26624]    new conv window [8192, 3] (BF16 values, exact in FP32)
  [:, 26624:]        new recurrent state [32, 128, 128] FP32
The engine writes the two states in place into its arena (read from the source slot, write the destination slot);
here a kernel writes them straight into their slices of the packed output (no extra copy of the state is needed).
"""
import torch
import torch.nn.functional as F

H, HV, K, V, CONV, Z = 16, 32, 128, 128, 8192, 4096
EPS = 1e-6
Y0, C0, S0 = 0, 2048, 2048 + CONV * 3
PACKED = S0 + HV * K * V


def pack(y, state, conv):
    B = y.shape[0]
    return torch.cat((y.float().reshape(B, -1), conv.float().reshape(B, -1), state.float().reshape(B, -1)), dim=1)


def _layer(x, w_in, conv_w, A_log, dt_bias, norm_w, w_out, state, conv_state, dt, rnd):
    """rnd(t) rounds to the reference precision (BF16) or is the identity (exact)."""
    B = x.shape[0]
    proj = rnd(x.to(dt) @ w_in.to(dt).T)
    qkv, z, a, b = proj.split([CONV, Z, HV, HV], dim=-1)
    window = torch.cat((conv_state.to(dt), qkv[:, :, None]), dim=-1)            # [B, C, 4]
    conv = rnd((window * conv_w.to(dt)[:, 0][None]).sum(-1))
    mixed = rnd(F.silu(conv))
    new_conv = window[..., 1:]
    q, k, v = mixed.split([H * K, H * K, HV * V], dim=-1)
    q = q.reshape(B, H, K).repeat_interleave(HV // H, dim=1)
    k = k.reshape(B, H, K).repeat_interleave(HV // H, dim=1)
    v = v.reshape(B, HV, V)
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * K ** -0.5
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    beta = rnd(torch.sigmoid(b))
    g = -A_log.to(dt).exp() * F.softplus(a + dt_bias.to(dt))
    S = state.to(dt) * g.exp()[..., None, None]
    vn = (v - torch.einsum("bhkv,bhk->bhv", S, k)) * beta[..., None]
    S = S + k[..., :, None] * vn[..., None, :]
    o = rnd(torch.einsum("bhkv,bhk->bhv", S, q))
    normed = rnd(o * torch.rsqrt((o * o).mean(-1, keepdim=True) + EPS))
    normed = rnd(norm_w.to(dt) * normed)
    core = rnd(normed * torch.sigmoid(z.reshape(B, HV, V)))
    y = rnd(core.reshape(B, HV * V) @ w_out.to(dt).T)
    return y, S, new_conv


def reference(x, w_in, conv_w, A_log, dt_bias, norm_w, w_out, state, conv_state):
    bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
    y, S, c = _layer(x, w_in, conv_w, A_log, dt_bias, norm_w, w_out, state, conv_state, torch.float32, bf)
    return pack(y.to(torch.bfloat16), S, c.to(torch.bfloat16))


def exact(x, w_in, conv_w, A_log, dt_bias, norm_w, w_out, state, conv_state):
    """FP64 math with the BF16 rounding points of the checkpoint recipe: the reference's own error is then only its
    FP32 accumulation, so a narrowed state or a skipped rounding stands out in the error ratio."""
    bf = lambda t: t.to(torch.bfloat16).double()  # noqa: E731
    y, S, c = _layer(x, w_in, conv_w, A_log, dt_bias, norm_w, w_out, state, conv_state, torch.float64, bf)
    B = y.shape[0]
    return torch.cat((y.reshape(B, -1), c.reshape(B, -1), S.reshape(B, -1)), dim=1)
