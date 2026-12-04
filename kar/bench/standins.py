"""The Hopper stand-ins (engine/resin .../deepseek_v41/hopper.py) wrapped to each kar task's kernel_fn signature,
so they are timed and checked on exactly the task's inputs. Runs in the engine image."""
from types import SimpleNamespace

import torch


# ------------------------------------------------------------------------------------------------- K1
def k1_standin(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale):
    """Decode/verify/draft: hopper_fused_attention exactly as the runner calls it (per-row BF16 gathers)."""
    from resin_models_cuda.deepseek_v41.hopper import hopper_fused_attention

    attn = SimpleNamespace(n_local_heads=64, head_dim=512, n_local_groups=8, cos_sin=cos_sin, attn_sink=sink,
                           softmax_scale=scale)
    extra = ext_cache if ext_idx.shape[1] else None
    (out,) = hopper_fused_attention(attn, q, positions, win_cache, win_idx, extra_cache=extra,
                                    extra_indices=ext_idx if extra is not None else None)
    return out.view(q.shape[0], 64, 512)


def k1_standin_prefill(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale):
    """The runner's prefill path (attention.prefill_inputs + fused_attention(prefill=True)): gather the chunk's
    window rows and the compressed rows to BF16 once (here: the distinct rows actually referenced, which is cheaper
    than the runner's full-history gather), remap indices into that buffer, FlashMLA sm90 sparse prefill. Eager:
    torch.unique syncs the host, as the runner's prefill also runs eagerly."""
    from resin_models_cuda.deepseek_v41.hopper import hopper_fused_attention
    from resin_models_cuda.deepseek_v41.kernels import unpack_kv

    attn = SimpleNamespace(n_local_heads=64, head_dim=512, n_local_groups=8, cos_sin=cos_sin, attn_sink=sink,
                           softmax_scale=scale)
    parts, index = [], []
    offset = 0
    for cache, idx in ((win_cache, win_idx), (ext_cache, ext_idx)):
        if not idx.shape[1]:
            continue
        rows = torch.unique(idx[idx >= 0])
        parts.append(unpack_kv(cache, rows.int().contiguous()))
        pos = torch.searchsorted(rows, idx.clamp_min(0).long())
        index.append(torch.where(idx >= 0, pos + offset, -1).int())
        offset += rows.numel()
    values = torch.cat(parts)
    (out,) = hopper_fused_attention(attn, q, positions, values[:, None], torch.cat(index, -1), prefill=True)
    return out.view(q.shape[0], 64, 512)


# ------------------------------------------------------------------------------------------------- K4
_K4_PREP = {}


def k4_standin(x, idx, w, w13, s13, w2, s2, start):
    """RoutedExperts.local on sm90: FlashInfer SM90 CUTLASS W4A16 MoE after the MXFP8 fake-quant of the input. The
    weight interleave runs once per weight set (load time in the engine), outside the timed calls."""
    from resin_models_cuda.deepseek_v41.hopper import prepare_w4a16_experts, w4a16_moe

    key = (w13.data_ptr(), w2.data_ptr(), s13.data_ptr(), s2.data_ptr())
    if key not in _K4_PREP:
        _K4_PREP.clear()
        _K4_PREP[key] = prepare_w4a16_experts(
            w13.clone().view(torch.float4_e2m1fn_x2), s13.clone().view(torch.float8_e8m0fnu),
            w2.clone().view(torch.float4_e2m1fn_x2), s2.clone().view(torch.float8_e8m0fnu))
        local, dev = w13.shape[0], x.device
        _K4_PREP["swiglu"] = (torch.ones(local, device=dev), torch.zeros(local, device=dev),
                              torch.full((local,), 10.0, device=dev))
    local = w13.shape[0]
    out = w4a16_moe(x, idx, w, *_K4_PREP[key], *_K4_PREP["swiglu"], start=start, local=local)
    return out.float()


# ------------------------------------------------------------------------------------------------- K1 prefill, runner
def _k1_runner_buffers(q, win_cache, win_idx, ext_cache, ext_idx, ctx_rows):
    """The runner's prefill_inputs: BF16 copies of the chunk's window rows and of the WHOLE compressed history of the
    owner (ctx_rows rows), every chunk. Here the history is the ext pool (rows 0..pool-1, so ext indices map 1:1)
    plus filler rows up to the real history length, so the gather moves as many bytes as the runner's."""
    from resin_models_cuda.deepseek_v41.kernels import unpack_kv

    rows = torch.unique(win_idx[win_idx >= 0])
    window = unpack_kv(win_cache, rows.int().contiguous())
    pos = torch.searchsorted(rows, win_idx.clamp_min(0).long())
    w_index = torch.where(win_idx >= 0, pos, -1).int()
    pool = ext_cache.shape[0] * ext_cache.shape[1]
    hist_rows = (torch.arange(max(ctx_rows, pool), device=q.device) % pool).int()
    history = unpack_kv(ext_cache, hist_rows)
    e_index = torch.where(ext_idx >= 0, ext_idx + window.shape[0], -1).int()
    return torch.cat((window, history)), torch.cat((w_index, e_index), -1)


def k1_standin_prefill_runner(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale):
    """Per layer, as the runner runs prefill today when a layer owns the compressed gather (upper bound: the owner's
    history is re-gathered every chunk; consumers of the same owner reuse it)."""
    from resin_models_cuda.deepseek_v41.hopper import hopper_fused_attention

    ratio = 128 // ext_cache.shape[1]          # C1: 128 compressed rows per page (one per token); C2: 64
    ctx_rows = (cos_sin.shape[0] - 8) // ratio   # inputs.make builds cos_sin for ctx + 8 positions
    values, index = _k1_runner_buffers(q, win_cache, win_idx, ext_cache, ext_idx, ctx_rows)
    attn = SimpleNamespace(n_local_heads=64, head_dim=512, n_local_groups=8, cos_sin=cos_sin, attn_sink=sink,
                           softmax_scale=scale)
    (out,) = hopper_fused_attention(attn, q, positions, values[:, None], index, prefill=True)
    return out.view(q.shape[0], 64, 512)


def k1_native(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale):
    """Lane K's interim K1 kernel as integrated in the engine (sm90/k1_sparse_mla.py)."""
    from resin_models_cuda.deepseek_v41.sm90.k1_sparse_mla import kernel_fn

    return kernel_fn(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale)
