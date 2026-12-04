"""sm90 (H200) op tests for lane K's K1 native sparse-attention kernel (deepseek_v41/sm90/k1_sparse_mla.py) on the
hazards test_deepseek_v41_hopper_gpu.py::test_k1_native_attention does not reach:

* rows addressed more than 2 GiB past a cache view's base (the engine's slab pool is tens of GB);
* prefill index translation (attention.prefill_native_rows) on a real DeviceCache, including the empty tables of
  bounded replay and a one-token C2 prefill, against the BF16-gather path (attention.prefill_inputs);
* C1 compressed pages (128 FP4 rows per page) and caches whose base or page stride is not 16-byte aligned.

The native kernel is forced (ARC_HOPPER_ATTN=native), so these tests run whatever the default backend is. The
references are written here: the checkpoint's sparse_attn semantics in fp32 on exactly dequantized cache rows.
Every test appends one JSON record (name, measured errors, tolerances, GPU) to $ARC_OPTEST_REPORT.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="the K1 native kernel runs on Hopper",
)
DEVICE = torch.device("cuda", 0)
FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
FP8_ROW, FP4_ROW = 528, 288  # native cache rows: 512 FP8 + 16 UE8M0 scales; 256 B of FP4 pairs + 32 E4M3 scales
TOL = 1e-2  # relative L2 vs the fp32 reference, as in test_k1_native_attention


def record(name, **metrics):
    row = {"test": name, "gpu": torch.cuda.get_device_name(0), **metrics}
    path = os.environ.get("ARC_OPTEST_REPORT")
    if path:
        with open(path, "a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
    print(json.dumps(row, default=float))


def rel_l2(actual, expected):
    actual, expected = actual.float(), expected.float()
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-30))


# ---------------------------------------------------------------------------------------------- references


def ref_unpack_fp8_rows(rows_u8):
    values = rows_u8[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    exps = rows_u8[:, 512:528].long()
    return values * torch.exp2((exps - 127).float()).repeat_interleave(32, 1)


def ref_unpack_fp4_rows(rows_u8):
    lut = torch.tensor(FP4 + [-v for v in FP4], device=rows_u8.device)
    raw = rows_u8[:, :256].long()
    values = torch.stack((lut[raw & 15], lut[(raw >> 4) & 15]), -1).flatten(1)
    scales = rows_u8[:, 256:288].contiguous().view(torch.float8_e4m3fn).float()
    return values * scales.repeat_interleave(16, 1)


def ref_rope(x, positions, freqs_cis, inverse=False):
    """inference/model.py apply_rotary_emb on the last 64 dims; x [rows, heads, dim]."""
    out = x.clone()
    tail = out[..., -64:].float()
    c = torch.view_as_complex(tail.unflatten(-1, (32, 2)).contiguous())
    f = freqs_cis[positions.long()]
    if inverse:
        f = f.conj()
    out[..., -64:] = torch.view_as_real(c * f[:, None]).flatten(-2).to(x.dtype)
    return out


def ref_sparse_attention(q, kv, sink, indices, scale):
    """inference/kernel.py sparse_attn in fp32: q [rows, 64, 512], kv [n, 512], indices [rows, k] (-1 = none)."""
    valid = indices >= 0
    gathered = kv[indices.clamp_min(0).long()].float()
    scores = torch.einsum("rhd,rtd->rht", q.float(), gathered) * scale
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    peak = torch.maximum(scores.amax(-1), torch.full_like(scores[..., 0], -1e30))
    weights = torch.exp(scores - peak[..., None])
    total = weights.sum(-1) + torch.exp(sink.float()[None] - peak)
    return (torch.einsum("rht,rtd->rhd", weights, gathered) / total[..., None]).to(q.dtype)


def freqs(seqlen=8192):
    from resin_models_cuda.deepseek_v41.primitives import precompute_freqs_cis

    return precompute_freqs_cis(64, seqlen, 65536, 160000.0, 16, 32, 1).to(DEVICE)


def reference(attn, f, q, positions, kv, indices):
    """Q-RoPE, attention with sink, inverse O-RoPE; grouped [rows, 8, 4096] like the engine's output."""
    rows = indices.shape[0]
    flat = positions.flatten()
    out = ref_sparse_attention(ref_rope(q.reshape(rows, 64, 512), flat, f), kv, attn.attn_sink, indices,
                               attn.softmax_scale)
    return ref_rope(out, flat, f, inverse=True).reshape(rows, 8, 8 * 512)


# ---------------------------------------------------------------------------------------------- shared setup


@pytest.fixture
def native(monkeypatch):
    """Select lane K's kernel whatever the default is; yields the kernel_fn the dispatch resolved."""
    from resin_models_cuda.deepseek_v41 import hopper

    monkeypatch.setenv("ARC_HOPPER_ATTN", "native")
    hopper._k1_kernel.cache_clear()
    kernel = hopper._k1_kernel()
    assert kernel is not None, "ARC_HOPPER_ATTN=native but the K1 kernel did not import (see the RuntimeWarning)"
    yield kernel
    hopper._k1_kernel.cache_clear()


def attention_layer(f, **fields):
    from resin_models_cuda.deepseek_v41.attention import _cos_sin

    fields.setdefault("native_row_overflow", torch.zeros(2, dtype=torch.bool, device=DEVICE))  # model.py's per-layer row
    return SimpleNamespace(n_local_heads=64, head_dim=512, n_local_groups=8, cos_sin=_cos_sin(f),
                           attn_sink=torch.randn(64, device=DEVICE) * 2, softmax_scale=512 ** -0.5, **fields)


def packed_rows(count, fp4):
    from resin_models_cuda.deepseek_v41.attention import pack_kv

    return pack_kv(torch.randn(count, 512, device=DEVICE, dtype=torch.bfloat16), fp4=fp4)


def placed(rows, tokens, page_stride, offset):
    """``rows`` as a [pages, tokens, 1, row] cache view with the given page stride and storage offset (bytes)."""
    pages, width = rows.shape[0] // tokens, rows.shape[1]
    storage = torch.zeros(pages * page_stride + offset, dtype=torch.uint8, device=DEVICE)
    view = storage.as_strided((pages, tokens, 1, width), (page_stride, width, width, 1), offset)
    view.copy_(rows.view(pages, tokens, 1, width))
    return view


def compact(rows, tokens):
    return rows.reshape(-1, tokens, 1, rows.shape[-1]).clone()


def aligned16(cache):
    """The kernel wrapper's rule for the vector-load path (k1_sparse_mla._aligned16)."""
    return cache.data_ptr() % 16 == 0 and cache.stride(0) % 16 == 0 and cache.stride(1) % 16 == 0


def decode_inputs(batch, queries, n_window, n_extra, width=512):
    q = torch.randn(batch, queries, 64 * 512, device=DEVICE, dtype=torch.bfloat16)
    pos = torch.randint(100, 8000, (batch, queries), device=DEVICE)
    win = torch.randint(0, n_window, (batch, queries, 128), device=DEVICE, dtype=torch.int32)
    win[..., :17] = -1
    ext = torch.randint(0, n_extra, (batch, queries, width), device=DEVICE, dtype=torch.int32)
    ext[..., width * 3 // 4:] = -1
    win[0, 0] = ext[0, 0] = -1  # a row with no key at all: its output must be exactly 0
    return q, pos, win, ext


def decode_reference(attn, f, q, pos, w_rows, win, e_rows, ext):
    rows = win.shape[0] * win.shape[1]
    deq_w = ref_unpack_fp8_rows(w_rows).bfloat16()
    kv = torch.cat((deq_w, ref_unpack_fp4_rows(e_rows).bfloat16()))
    idx = torch.cat((win.reshape(rows, -1), torch.where(ext >= 0, ext + deq_w.shape[0], -1).reshape(rows, -1)), -1)
    return reference(attn, f, q, pos, kv, idx)


# ---------------------------------------------------------------------------------------------- (a) > 2 GiB pool

ENGINE_PARENT = 43 * 128 * FP8_ROW  # one slab parent of the engine's window group: 43 layers x 128 FP8 rows


@pytest.mark.parametrize("extra_tokens", [64, 128], ids=["c2_fp4", "c1_fp4"])
def test_k1_native_rows_past_2gib(native, extra_tokens):
    """A pool larger than 2 GiB laid out like the engine slab (page stride = one 43-layer parent; the window view at
    layer 40's offset and an FP4 view at another, both nonzero), with every referenced row in the last pages, more
    than 2^31 bytes past the view's base. The output must equal the same rows in a compact pool bit for bit (the
    kernel's arithmetic does not depend on where a row lives) and match the reference. An int32 row address wraps
    here; the pools of test_k1_native_attention are a few MB and cannot show it."""
    from resin_models_cuda.deepseek_v41.hopper import native_sparse_attention

    torch.manual_seed(41 + extra_tokens)
    f = freqs()
    attn = attention_layer(f)
    pages, first = 760, 745
    window_offset, extra_offset = 40 * 128 * FP8_ROW, 3 * 128 * FP8_ROW
    assert first * ENGINE_PARENT > 2**31
    storage = torch.zeros(pages * ENGINE_PARENT, dtype=torch.uint8, device=DEVICE)
    window = storage.as_strided((pages, 128, 1, FP8_ROW), (ENGINE_PARENT, FP8_ROW, FP8_ROW, 1), window_offset)
    extra = storage.as_strided((pages, extra_tokens, 1, FP4_ROW), (ENGINE_PARENT, FP4_ROW, FP4_ROW, 1),
                               extra_offset)
    used = pages - first
    w_rows, e_rows = packed_rows(used * 128, False), packed_rows(used * extra_tokens, True)
    window[first:].copy_(w_rows.view(used, 128, 1, FP8_ROW))
    extra[first:].copy_(e_rows.view(used, extra_tokens, 1, FP4_ROW))
    q, pos, win, ext = decode_inputs(5, 6, w_rows.shape[0], e_rows.shape[0])
    far_win = torch.where(win >= 0, win + first * 128, -1)
    far_ext = torch.where(ext >= 0, ext + first * extra_tokens, -1)
    (far,) = native_sparse_attention(attn, q, pos, window, far_win, extra_cache=extra, extra_indices=far_ext)
    (near,) = native_sparse_attention(attn, q, pos, compact(w_rows, 128), win,
                                      extra_cache=compact(e_rows, extra_tokens), extra_indices=ext)
    ref = decode_reference(attn, f, q, pos, w_rows, win, e_rows, ext)
    torch.cuda.synchronize()
    err, far_err = rel_l2(near, ref), rel_l2(far, ref)
    bit_equal = bool(torch.equal(far, near))
    empty_max = float(far[0].abs().max())
    record("K1_native_rows_past_2gib", extra_tokens_per_page=extra_tokens, pool_gib=storage.numel() / 2**30,
           first_page_byte_past_base=first * ENGINE_PARENT, rel_l2=err, far_rel_l2=far_err, bit_equal=bit_equal,
           empty_row_max_abs=empty_max, kernel=native.__module__, tol=TOL)
    assert bit_equal and err < TOL and empty_max == 0.0


# ---------------------------------------------------------------------------------------------- (b) prefill rows

PREFILL_TOKENS = 2048
PREFILL_RATIOS = (0, 2, 1)  # layer 0: SWA only; 1: C2 (64 FP4 rows per page); 2: C1 (128 FP4 rows per page)
PREFILL_CASES = {
    # name: (layer, query positions, capacity = tokens in the cache after this chunk, swa_start or None)
    "replay_off_swa_only": (0, range(1888, 2048), 2048, None),
    "replay_off_c2": (1, range(1888, 2048), 2048, None),
    "swa_start_c1": (2, range(1888, 2048), 2048, 1950),
    # bounded replay: a chunk that ends before the replay suffix keeps one placeholder query and has no SWA history
    "window_table_empty_c1": (2, [2047], 2048, 7146),
    # the first token of a prompt: capacity // 2 == 0 compressed entries
    "one_token_c2": (1, [0], 1, None),
}


def prefill_cache():
    """A DeviceCache (the engine's slab views and page tables) with 2,048 tokens of pages on shuffled parents:
    window pages one per parent (page stride = 3 layers x 128 FP8 rows), compressed pages two per parent."""
    from resin.backend.cuda.slab import DevicePageGroup
    from resin_models_cuda.deepseek_v41.cache import CacheGeometry, DeviceCache

    blocks = PREFILL_TOKENS // 128
    geometry = CacheGeometry(
        attention_layers=3, kv_sources=(1, 2), ratios=PREFILL_RATIOS, compressed_offsets=(None, 0, 64 * FP4_ROW),
        index_offsets=(None, None, None), compressor_sources=(1, 2), packings=(1, 2, 1, 1),
        parent_bytes=3 * 128 * FP8_ROW, max_write_tokens=PREFILL_TOKENS, window_size=128, draft_tokens=8)
    parents = (torch.randperm(blocks + blocks // 2) + 1).int().to(DEVICE)  # parent 0 is never a page
    column = torch.arange(blocks, device=DEVICE)
    zero = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    window = DevicePageGroup(parents[:blocks][None], torch.zeros(1, blocks, dtype=torch.int32, device=DEVICE), zero)
    compressed = DevicePageGroup(parents[blocks:][column // 2][None], (column % 2).int()[None], zero)
    storage = torch.zeros(1 + blocks + blocks // 2 + geometry.guard_parents, geometry.parent_bytes,
                          dtype=torch.uint8, device=DEVICE)
    return DeviceCache(geometry, (window, compressed, window, window), storage)


def fill_prefill_cache(cache, layer, ratio):
    """Write every position's window row (and every compressed entry of ``ratio``) through the engine's row
    mapping; returns the exactly dequantized rows by position (and by compressed entry)."""
    from resin_models_cuda.deepseek_v41.attention import store_kv

    positions = torch.arange(PREFILL_TOKENS, device=DEVICE)[None]
    rows = packed_rows(PREFILL_TOKENS, False)
    store_kv(cache.window_cache(layer), cache.window_rows(positions), rows)
    if not ratio:
        return ref_unpack_fp8_rows(rows).bfloat16(), None
    entries = PREFILL_TOKENS // ratio
    compressed = packed_rows(entries, True)
    store_kv(cache.compressed_cache(layer), cache.compressed_rows(layer, ratio, positions[:, :entries] * ratio),
             compressed)
    return ref_unpack_fp8_rows(rows).bfloat16(), ref_unpack_fp4_rows(compressed).bfloat16()


def indexer_selection(positions, ratio, capacity, topk=512):
    """Top-k compressed entries per query as the indexer returns them: distinct, causal (entry j is complete once
    (p + 1) // ratio > j), some dropped, -1 padded."""
    count = positions.shape[1]
    entries = capacity // ratio
    out = torch.full((1, count, topk), -1, dtype=torch.int32, device=DEVICE)
    if not entries:
        return out
    complete = (positions[0].long() + 1) // ratio
    scores = torch.rand(count, entries, device=DEVICE)
    scores[torch.arange(entries, device=DEVICE)[None] >= complete[:, None]] = -1.0
    k = min(topk, entries)
    top, chosen = scores.topk(k, -1)
    keep = (top >= 0) & (torch.rand(count, k, device=DEVICE) > 0.2)
    out[0, :, :k] = torch.where(keep, chosen, -1).int()
    return out


@pytest.mark.parametrize("case", list(PREFILL_CASES))
def test_k1_native_prefill_rows(native, case):
    """attention.prefill_native_rows (Hopper K1 prefill: window and selected compressed keys as native cache rows)
    against attention.prefill_inputs (BF16 copies of the history + sparse prefill), on a real DeviceCache, called the
    way model.py calls them. Both must give the same attention output, and both must match a reference that builds
    each query's keys from positions alone (window max(swa_start, p - 127)..p, plus the selected entries). Covers
    replay off, swa_start > 0, a window table with no rows (chunk ending before swa_start) and an empty compressed
    table (one-token C2 prefill); the two empty tables raised IndexError on the native path before adbceaa."""
    from resin_models_cuda.deepseek_v41 import attention
    from resin_models_cuda.deepseek_v41.hopper import _flash_mla_sm90

    layer_id, chunk, capacity, swa_start = PREFILL_CASES[case]
    ratio = PREFILL_RATIOS[layer_id]
    torch.manual_seed(50 + list(PREFILL_CASES).index(case))
    f = freqs()
    layer = attention_layer(f, layer_id=layer_id, window_size=128, ratio=ratio)
    cache = prefill_cache()
    deq_window, deq_compressed = fill_prefill_cache(cache, layer_id, ratio)
    positions = torch.tensor([list(chunk)], dtype=torch.int32, device=DEVICE)
    count = positions.shape[1]
    metadata = SimpleNamespace(positions=positions,
                               valid_token_mask=torch.ones(count, dtype=torch.bool, device=DEVICE))
    selected = indexer_selection(positions, ratio, capacity) if ratio else None

    def runtime():
        state = {} if selected is None else {"indices": selected}
        if swa_start is not None:
            state["swa_start"] = swa_start
        return state

    query = torch.randn(1, count, 64, 512, device=DEVICE, dtype=torch.bfloat16)
    # native rows (model.py, Hopper K1 branch)
    window_rows, extra_rows = attention.prefill_native_rows(layer, cache, metadata, capacity, runtime())
    (native_out,) = attention.fused_attention(
        layer, query, positions, cache.window_cache(layer_id), window_rows,
        extra_cache=cache.compressed_cache(layer_id) if extra_rows is not None else None, extra_indices=extra_rows)
    # BF16 gather (model.py, non-native prefill branch)
    values, indices = attention.prefill_inputs(layer, cache, metadata, capacity, runtime())
    (gather_out,) = attention.fused_attention(layer, query, positions, values[:, None], indices, prefill=True)
    # reference: keys from positions, values by position / compressed entry
    keys = positions[0].long()[:, None] - 127 + torch.arange(128, device=DEVICE)
    window_ref = torch.where(keys >= (swa_start or 0), keys, -1)
    kv, idx = deq_window[:capacity], window_ref
    if ratio:
        kv = torch.cat((kv, deq_compressed[: capacity // ratio]))
        idx = torch.cat((idx, torch.where(selected[0] >= 0, selected[0].long() + capacity, -1)), -1)
    ref = reference(layer, f, query, positions, kv, idx)
    torch.cuda.synchronize()
    err, gather_err, between = rel_l2(native_out, ref), rel_l2(gather_out, ref), rel_l2(native_out, gather_out)
    window_keys, ref_window_keys = int((window_rows >= 0).sum()), int((window_ref >= 0).sum())
    ref_max = float(ref.float().abs().max())  # every case has a visible key, so a zero reference would be vacuous
    record("K1_native_prefill_rows", case=case, ratio=ratio, rows=count, capacity=capacity, swa_start=swa_start,
           window_keys=window_keys, extra_keys=0 if extra_rows is None else int((extra_rows >= 0).sum()),
           ref_max_abs=ref_max, rel_l2=err, gather_rel_l2=gather_err, native_vs_gather_rel_l2=between,
           gather_backend="flashmla_sm90" if _flash_mla_sm90() is not None else "torch",
           kernel=native.__module__, tol=TOL)
    assert window_keys == ref_window_keys and ref_max > 0
    assert (extra_rows is None) == (not ratio)
    assert err < TOL and gather_err < TOL and between < TOL


# ---------------------------------------------------------------------------------------------- (c) layouts


LAYOUTS = ["c1_128_rows_per_page", "unaligned_base", "unaligned_page_stride"]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_k1_native_c1_pages_and_unaligned(native, layout):
    """C1 layers keep 128 FP4 rows per compressed page (test_k1_native_attention covers 64), here on strided pages
    at a nonzero offset; and caches whose base or page stride is not 16-byte aligned take the kernel's byte-load
    path (ALIGN=False), which no other test reaches. Each must match the reference and equal the aligned 64-row
    layout bit for bit."""
    from resin_models_cuda.deepseek_v41.hopper import native_sparse_attention

    torch.manual_seed(61 + LAYOUTS.index(layout))
    f = freqs()
    attn = attention_layer(f)
    n = 24 * 128
    w_rows, e_rows = packed_rows(n, False), packed_rows(n, True)
    q, pos, win, ext = decode_inputs(2, 6, n, n)
    (base,) = native_sparse_attention(attn, q, pos, compact(w_rows, 128), win, extra_cache=compact(e_rows, 64),
                                      extra_indices=ext)
    if layout == "c1_128_rows_per_page":  # the engine's C1 page: 128 x 288 B inside a 202,752 B parent slot
        window, extra = compact(w_rows, 128), placed(e_rows, 128, 202752, 3 * 64 * FP4_ROW)
    elif layout == "unaligned_base":
        window, extra = placed(w_rows, 128, 2 * 128 * FP8_ROW, 1), placed(e_rows, 64, 64 * FP4_ROW, 3)
    else:
        window, extra = placed(w_rows, 128, 128 * FP8_ROW + 8, 0), placed(e_rows, 64, 64 * FP4_ROW + 8, 0)
    vector_loads = (aligned16(window), aligned16(extra))
    assert vector_loads == ((True, True) if layout == "c1_128_rows_per_page" else (False, False))
    (out,) = native_sparse_attention(attn, q, pos, window, win, extra_cache=extra, extra_indices=ext)
    ref = decode_reference(attn, f, q, pos, w_rows, win, e_rows, ext)
    torch.cuda.synchronize()
    err, base_err = rel_l2(out, ref), rel_l2(base, ref)
    bit_equal = bool(torch.equal(out, base))
    record("K1_native_c1_pages_and_unaligned", layout=layout, extra_tokens_per_page=extra.shape[1],
           aligned16=list(vector_loads), rel_l2=err, aligned_64_row_rel_l2=base_err, bit_equal=bit_equal,
           kernel=native.__module__, tol=TOL)
    assert err < TOL and base_err < TOL and bit_equal
