"""Fused KV + QSA index-key scatter kernel for Qwen4 full-attention layers.

Replaces per-layer ``cache.page_locations`` + ``cache.index_key_rows`` (~15 tiny torch ops)
and three separate ``index_put`` launches (keys, values, index_rows) with one Triton kernel
reusing the step's cached layer-0 addresses (``pages(L) = pages(0) + L``,
``index_rows(L) = index_rows(0) + L * PAGE_TOKENS``).
"""

# No `from __future__ import annotations`: Triton's constexpr parser evaluates annotations.
from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

PAGE_TOKENS = 128


@triton.jit
def _write_kv_index_kernel(
    cache_keys_ptr,
    cache_values_ptr,
    cache_index_ptr,
    key_ptr,
    value_ptr,
    index_key_ptr,
    base_pages_ptr,
    offsets_ptr,
    base_index_rows_ptr,
    layer,
    key_token_stride,
    value_token_stride,
    index_token_stride,
    cache_page_stride,
    cache_tok_stride,
    KV_ELEMS: tl.constexpr,
    IDX_DIM: tl.constexpr,
    PAGE_TOK: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    base_page = tl.load(base_pages_ptr + tok).to(tl.int64)
    if base_page < 0:
        return
    page = base_page + layer
    off = tl.load(offsets_ptr + tok).to(tl.int64)
    idx_row = tl.load(base_index_rows_ptr + tok).to(tl.int64) + layer * PAGE_TOK

    kv_offs = tl.arange(0, KV_ELEMS)
    dst_kv = page * cache_page_stride + off * cache_tok_stride + kv_offs
    k_val = tl.load(key_ptr + tok * key_token_stride + kv_offs)
    v_val = tl.load(value_ptr + tok * value_token_stride + kv_offs)
    tl.store(cache_keys_ptr + dst_kv, k_val)
    tl.store(cache_values_ptr + dst_kv, v_val)

    idx_offs = tl.arange(0, IDX_DIM)
    ik_val = tl.load(index_key_ptr + tok * index_token_stride + idx_offs)
    tl.store(cache_index_ptr + idx_row * IDX_DIM + idx_offs, ik_val)


def write_kv_and_index(
    cache: Any,
    layer: int,
    key: Tensor,
    value: Tensor,
    index_key: Tensor,
    base_pages: Tensor,
    offsets: Tensor,
    base_index_rows: Tensor,
) -> None:
    """Write ``key``/``value`` [B, T, H_kv, D] and ``index_key`` [B, T, d_idx] into ``cache``."""
    tokens = base_pages.numel()
    if tokens == 0:
        return
    kv_elems = key.shape[-2] * key.shape[-1]
    idx_dim = index_key.shape[-1]
    if (
        not key.is_cuda
        or (kv_elems & (kv_elems - 1)) != 0
        or (idx_dim & (idx_dim - 1)) != 0
        or key.dtype != cache.keys.dtype
        or value.dtype != cache.values.dtype
        or index_key.dtype != cache.index_rows.dtype
        or cache.keys.stride(0) != cache.values.stride(0)
        or cache.keys.stride(1) != cache.values.stride(1)
        or cache.keys.stride(2) != key.shape[-1]
        or cache.keys.stride(3) != 1
        or cache.index_rows.stride(0) != idx_dim
        or cache.index_rows.stride(1) != 1
    ):
        valid = base_pages >= 0
        if bool(valid.all()):
            pages = base_pages + layer
            cache.keys[pages, offsets] = key.reshape(tokens, key.shape[-2], key.shape[-1])
            cache.values[pages, offsets] = value.reshape(tokens, value.shape[-2], value.shape[-1])
            cache.index_rows[base_index_rows + layer * PAGE_TOKENS] = index_key.reshape(tokens, idx_dim)
        elif bool(valid.any()):
            pages = base_pages[valid] + layer
            offs = offsets[valid]
            cache.keys[pages, offs] = key.reshape(tokens, key.shape[-2], key.shape[-1])[valid]
            cache.values[pages, offs] = value.reshape(tokens, value.shape[-2], value.shape[-1])[valid]
            cache.index_rows[base_index_rows[valid] + layer * PAGE_TOKENS] = index_key.reshape(
                tokens, idx_dim
            )[valid]
        return

    k_flat = key.reshape(tokens, kv_elems)
    v_flat = value.reshape(tokens, kv_elems)
    ik_flat = index_key.reshape(tokens, idx_dim)
    if k_flat.stride(1) != 1:
        k_flat = k_flat.contiguous()
    if v_flat.stride(1) != 1:
        v_flat = v_flat.contiguous()
    if ik_flat.stride(1) != 1:
        ik_flat = ik_flat.contiguous()

    cast(Any, _write_kv_index_kernel)[(tokens,)](
        cache.keys,
        cache.values,
        cache.index_rows,
        k_flat,
        v_flat,
        ik_flat,
        base_pages,
        offsets,
        base_index_rows,
        layer,
        k_flat.stride(0),
        v_flat.stride(0),
        ik_flat.stride(0),
        cache.keys.stride(0),
        cache.keys.stride(1),
        KV_ELEMS=kv_elems,
        IDX_DIM=idx_dim,
        PAGE_TOK=PAGE_TOKENS,
        num_warps=4,
    )


__all__ = ["write_kv_and_index"]
