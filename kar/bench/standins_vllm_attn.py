"""K1 adapters for the port of vLLM v0.33.0's Hopper prefill attention (resin_models_cuda.deepseek_v41.sm90.
vllm_sparse_prefill), timed by kar/engine_bench.py on K1's own inputs next to the stand-in
(standins.k1_standin_prefill_runner) and the native kernel (standins.k1_native). Runs in the engine image.

K1 hands a prefill chunk as cache-row indices; vLLM addresses a sequence by position through block tables. The
sequence view is rebuilt once per input set (in the engine: once per chunk, shared by every layer) and cached:
  * window: K1's window index of row r, column c is the cache row of position pos_r - 127 + c, so its page is the
    physical page of that logical page;
  * compressed history: like standins._k1_runner_buffers, history position k is pool row k % pool and the history is
    max(ctx // ratio, pool) rows long, so K1's extra indices (pool rows) are the top-k positions unchanged.

k1_vllm_prefill          the whole layer: gather (compressed history + window) -> combine -> RoPE -> FlashMLA -> RoPE
k1_vllm_prefill_attend   the same with the workspace gathered once per input set (time of steps 3-4 plus RoPE)
k1_vllm_prefill_kernel   FlashMLA + inverse RoPE only (indices, lengths and the rotated Q cached as well)
All three return identical outputs, so kar's checks apply to each.
"""
import torch

_PREP = {}


def _view(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx):
    from resin_models_cuda.deepseek_v41.sm90 import vllm_sparse_prefill as V

    key = tuple(t.data_ptr() for t in (q, positions, win_cache, win_idx, ext_cache, ext_idx))
    if key in _PREP:
        return _PREP[key]
    _PREP.clear()
    rows = q.shape[0]
    seq_len = cos_sin.shape[0] - 8  # inputs.make builds cos_sin for ctx + 8 positions; one request, positions end at ctx
    p0 = seq_len - rows
    if int(positions[0]) != p0 or int(positions[-1]) != seq_len - 1:
        raise ValueError("vLLM-style prefill adapter expects one request's consecutive chunk")
    gather_len = rows + min(p0, 127)
    wpos = positions[:, None].long() - 127 + torch.arange(128, device=q.device)
    ok = win_idx >= 0
    window_table = torch.zeros(1, -(-seq_len // 128), dtype=torch.int32, device=q.device)
    window_table[0, wpos[ok] // 128] = (win_idx[ok] // 128).int()
    ratio = 128 // ext_cache.shape[1] if ext_idx.shape[1] else 0
    n, table = 0, None
    if ratio:
        pages, tokens = ext_cache.shape[:2]
        n = max(seq_len // ratio, pages * tokens)
        table = (torch.arange(-(-n // tokens), device=q.device) % pages)[None].int()
    step = V.chunk_tensors(q.device, rows, seq_len, gather_len, {ratio: n} if ratio else {})
    # `inputs` keeps the keyed tensors alive, so no later allocation can reuse their addresses while cached.
    prep = dict(seq_len=seq_len, gather_len=gather_len, window_table=window_table, ratio=ratio, compressed_len=n,
                compressed_table=table, step=step, positions=positions.long(),
                inputs=(q, positions, win_cache, win_idx, ext_cache, ext_idx))
    _PREP[key] = prep
    return prep


def _common(prep, ext_cache, ext_idx):
    return dict(window_size=128, compressed_len=prep["compressed_len"], ratio=prep["ratio"],
                topk_indices=ext_idx.int() if prep["ratio"] else None, valid_rows=None, step=prep["step"])


def k1_vllm_prefill(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale):
    from resin_models_cuda.deepseek_v41.sm90 import vllm_sparse_prefill as V

    p = _view(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx)
    return V.sparse_prefill_attention(
        q, p["positions"], cos_sin, sink, scale, window_cache=win_cache, window_table=p["window_table"],
        seq_len=p["seq_len"], gather_len=p["gather_len"], window_size=128, compressed_cache=ext_cache,
        compressed_table=p["compressed_table"], compressed_len=p["compressed_len"], ratio=p["ratio"],
        topk_indices=ext_idx.int() if p["ratio"] else None, step=p["step"])


def _workspace(p, win_cache, ext_cache):
    from resin_models_cuda.deepseek_v41.sm90 import vllm_sparse_prefill as V

    if "kv" not in p:
        p["kv"] = V.gather_workspace(win_cache, p["window_table"], p["gather_len"], ext_cache, p["compressed_table"],
                                     p["compressed_len"], p["ratio"], p["step"])
    return p["kv"]


def k1_vllm_prefill_attend(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale):
    from resin_models_cuda.deepseek_v41.sm90 import vllm_sparse_prefill as V

    p = _view(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx)
    kv = _workspace(p, win_cache, ext_cache)
    return V.attend(q, p["positions"], cos_sin, sink, scale, kv, **_common(p, ext_cache, ext_idx))


def k1_vllm_prefill_kernel(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale):
    from resin_models_cuda.deepseek_v41.sm90 import vllm_sparse_prefill as V

    p = _view(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx)
    kv = _workspace(p, win_cache, ext_cache)
    if "qr" not in p:
        topk = ext_idx.int() if p["ratio"] else p["step"]["no_topk"]
        p["indices"], p["lengths"] = V.combine_topk_swa_indices(
            topk, p["step"]["query_start_loc"], p["step"]["seq_lens"], p["step"]["gather_lens"], 128, p["ratio"],
            ext_idx.shape[1] if p["ratio"] else 0, kv.shape[1], p["compressed_len"])
        p["qr"] = V.rope_rows(q, p["positions"], cos_sin, out=torch.empty_like(q))
    out, _, _ = V._flash_mla_sm90().flash_mla_sparse_fwd(p["qr"], kv.view(-1, 1, 512), p["indices"].unsqueeze(1),
                                                         scale, 512, sink.float(), p["lengths"])
    return V.rope_rows(out, p["positions"], cos_sin, inverse=True)


def k1_standin_flashmla(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale):
    """standins.k1_standin with the stage-1 path forced (per-row BF16 gathers + FlashMLA 15f13e5): hopper routes
    decode to the K1 native kernel whenever it is available, so the comparison pins the stand-in explicitly."""
    import resin_models_cuda.deepseek_v41.hopper as H
    from standins import k1_standin

    kernel = H._k1_kernel
    H._k1_kernel = lambda: None
    try:
        return k1_standin(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale)
    finally:
        H._k1_kernel = kernel
