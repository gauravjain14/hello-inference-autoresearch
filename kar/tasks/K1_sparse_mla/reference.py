"""K1: DeepSeek-V4.1 sparse MLA attention over the native cache rows (decode, verify, DSpark draft and prefill).

out[r] = InvRoPE( SparseAttn( RoPE(q[r]), rows(win_idx[r]) ++ rows(ext_idx[r]), sink ) )

* q [rows, 64, 512] BF16 is the Q-B projection output (64 heads, head_dim 512, RoPE on the last 64 features).
* Keys and values are the same 512-wide latent row (MQA, one KV head): the 128-row sliding window from the FP8 cache
  (528 B rows) plus `ext_idx` rows from the extra cache: the indexer's top-512 compressed rows (FP4, 288 B rows) for
  compressed layers, the DSpark draft rows (FP8) for draft layers, or none (empty ext_idx) for SWA-only layers.
  Index -1 = no key. Indices address cache rows as page * tokens_per_page + slot; caches are strided page views.
* Softmax with an attention sink: p = exp(s - m) / (sum exp(s - m) + exp(sink[h] - m)); a row with no key gives 0.
* Precision (the checkpoint's reference path, which the Hopper stand-in reproduces): RoPE in fp32 rounded to BF16,
  scores and softmax in fp32 on exactly dequantized rows, the attention output rounded to BF16, inverse RoPE in fp32 on
  that BF16 output, rounded to BF16.
"""
import torch

from v41fmt import dequant_rows, gather_rows, rope

ROW_CHUNK = 128


def _attend(qr, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale, work):
    rows = qr.shape[0]
    out = torch.empty(rows, 64, 512, dtype=work, device=qr.device)
    for lo in range(0, rows, ROW_CHUNK):
        hi = min(rows, lo + ROW_CHUNK)
        idx_w, idx_e = win_idx[lo:hi], ext_idx[lo:hi]
        kv = dequant_rows(gather_rows(win_cache, idx_w).reshape(-1, win_cache.shape[-1]), work).reshape(
            hi - lo, idx_w.shape[1], 512)
        valid = idx_w >= 0
        if idx_e.shape[1]:
            kv_e = dequant_rows(gather_rows(ext_cache, idx_e).reshape(-1, ext_cache.shape[-1]), work).reshape(
                hi - lo, idx_e.shape[1], 512)
            kv = torch.cat((kv, kv_e), 1)
            valid = torch.cat((valid, idx_e >= 0), 1)
        scores = torch.einsum("rhd,rtd->rht", qr[lo:hi].to(work), kv) * scale
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        peak = torch.maximum(scores.amax(-1), torch.full_like(scores[..., 0], -1e30))
        weights = torch.exp(scores - peak[..., None])
        total = weights.sum(-1) + torch.exp(sink.to(work)[None] - peak)
        out[lo:hi] = torch.einsum("rht,rtd->rhd", weights, kv) / total[..., None]
    return out


def reference(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale):
    qr = rope(q, positions, cos_sin)                                         # fp32 math, BF16 result
    out = _attend(qr, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale, torch.float32)
    return rope(out.to(torch.bfloat16), positions, cos_sin, inverse=True)     # BF16 output, BF16 inverse RoPE


def exact(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale):
    qr = rope(q.double(), positions, cos_sin)
    out = _attend(qr, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale, torch.float64)
    return rope(out, positions, cos_sin, inverse=True)
