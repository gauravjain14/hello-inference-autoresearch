"""One Qwen4 prefill hyper-connection step: the previous block's gated residual add, then the next
``Qwen4GatedResidual.forward``, the engine's current op on BF16 tensors.

Engine source (Resin, this branch): resin_models_cuda/qwen4/model.py ``inject`` + ``Qwen4GatedResidual.forward``
(+ ``Qwen4RMSNorm`` with group=2048), as ``Qwen4TextModel.forward`` (prefill) runs them between blocks:

  hyper  = hyper + bf16(output[:, None, :] * w_prev[:, :, None])           (BF16 ops, one rounding each)
  normed = bf16(x * rsqrt(mean_group(x^2) + 1e-6) * (1 + norm_w))           (FP32 math per 2048-wide stream)
  down   = bf16(normed @ projection[:256].T)   (FP32 accumulate)            projection = [down (256); inject (4)] x 8192
  mix    = bf16(sigmoid(bf16(bf16(silu(down / 4)) @ up_w.T)))                up_w [8192, 256]
  mixed  = bf16(mean_s(bf16(mix_s * normed_s)))                             (FP32 sum of the 4 streams)
  w_new  = 2 * bf16(sigmoid(bf16(normed @ projection[256:].T) / 4))         the next block's inject weights

Returns ONE packed BF16 tensor [T, 10248] (kar's generic canaries take one output):
  [:, 0:8192]      new hyper state (the injected residual streams)
  [:, 8192:10240]  mixed (the block input)
  [:, 10240:10244] w_new (inject weights of this hyper-connection, consumed by the next step)
  [:, 10244:10248] zeros (row padding to a 16-byte multiple)
"""
import torch
import torch.nn.functional as F

HIDDEN, STREAMS, LOWRANK = 2048, 4, 256
WIDTH = HIDDEN * STREAMS
EPS = 1e-6
H0, M0, W0, PACKED = 0, WIDTH, WIDTH + HIDDEN, WIDTH + HIDDEN + 8


def _step(hyper, output, w_prev, norm_w, projection, up_w, dt, rnd):
    """rnd(t) rounds to BF16 (and back to dt) at each point the BF16 reference rounds."""
    T = hyper.shape[0]
    hyper = rnd(hyper.to(dt) + rnd(output.to(dt)[:, None, :] * w_prev.to(dt)[:, :, None]).reshape(T, WIDTH))
    grouped = hyper.unflatten(-1, (STREAMS, HIDDEN))
    normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + EPS)
    normed = rnd(normalized.flatten(-2) * (1.0 + norm_w.to(dt)))
    projected = rnd(normed @ projection.to(dt).T)
    down, logits = projected[:, :LOWRANK], projected[:, LOWRANK:]
    mix = rnd(F.silu(down / STREAMS))
    mix = rnd(torch.sigmoid(rnd(mix @ up_w.to(dt).T)))
    products = rnd(mix.unflatten(-1, (STREAMS, HIDDEN)) * normed.unflatten(-1, (STREAMS, HIDDEN)))
    mixed = rnd(products.mean(-2))
    w_new = 2 * rnd(torch.sigmoid(logits / STREAMS))
    pad = torch.zeros(T, 4, dtype=dt, device=hyper.device)
    return torch.cat((hyper, mixed, w_new, pad), dim=1)


def _torch_engine(hyper, output, w_prev, norm_w, projection, up_w):
    """The engine's ops verbatim (model.py inject + Qwen4GatedResidual.forward on BF16 tensors)."""
    T = hyper.shape[0]
    hyper = hyper + (output.unsqueeze(-2) * w_prev.unsqueeze(-1)).flatten(-2)
    grouped = hyper.float().unflatten(-1, (-1, HIDDEN))
    normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + EPS)
    normed = (normalized.flatten(-2) * (1.0 + norm_w.float())).to(hyper.dtype)
    down_w, inject_w = projection[:LOWRANK], projection[LOWRANK:]
    mix = F.silu(F.linear(normed, down_w) / STREAMS)
    mix = torch.sigmoid(F.linear(mix, up_w))
    streams = (STREAMS, HIDDEN)
    mixed = (mix.unflatten(-1, streams) * normed.unflatten(-1, streams)).mean(-2)
    w_new = 2 * torch.sigmoid(F.linear(normed, inject_w) / STREAMS)
    pad = torch.zeros(T, 4, dtype=hyper.dtype, device=hyper.device)
    return torch.cat((hyper, mixed, w_new, pad), dim=1)


def reference(hyper, output, w_prev, norm_w, projection, up_w):
    return _torch_engine(hyper, output, w_prev, norm_w, projection, up_w)


def exact(hyper, output, w_prev, norm_w, projection, up_w):
    """FP64 math with the BF16 rounding points of the engine's op: the reference's own error is then only its FP32
    accumulation order (and exp/rsqrt), so a skipped rounding or a narrowed accumulation stands out."""
    bf = lambda t: t.to(torch.bfloat16).double()  # noqa: E731
    return _step(hyper, output, w_prev, norm_w, projection, up_w, torch.float64, bf)
