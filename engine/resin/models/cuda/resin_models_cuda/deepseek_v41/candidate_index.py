"""Exact candidate scoring for the CED consumer indexer layers on the FP8 index cache (Hopper). Default off.

DeepSeek-V4.1's CED consumers (index layers 24, 28, 32, 36) keep only the keys in the candidate source's (layer 20)
top-2048 8-key blocks. On sm_100 DeepGEMM scores only those keys (fp8_fp4_paged_sparse_mqa_logits). On sm_90 the FP8
port (vllm_indexer) scores every visible key, sets the rest to -inf (apply_candidate_mask) and takes the top 512.
This module scores only the candidate keys on sm_90 and returns the same top-512 index set as that full path.

Setting: ARC_INDEXER_CANDIDATE_SCORING=1 (default 0, off) and ARC_INDEXER_CANDIDATE_MIN_KEYS (default 131072): a
consumer call whose key capacity is at or below the minimum keeps the full path. Both paths return the same set, so
the minimum only picks the faster one. The runner agrees both values across ranks at load
(cuda.rank_invariant_settings); op tests read the environment.

Candidate path, per consumer call:
  order     each row's candidate blocks in ascending order (-1 and blocks at or past the row's end go last), and the
            row's candidate key count n: the keys of those blocks below the row's length. Only the newest block
            can be partial, and it sorts last, so compact column j is the row's j-th candidate key in key order.
  gather    byte copies of those keys' FP8 values and fp32 scales: into 64-key paged blocks for the decode kernel,
            into contiguous rows for the prefill kernel (row r's keys start at r * 2048 * 8).
  score     the same DeepGEMM kernel as the full path (paged for decode, fp8_fp4_mqa_logits for prefill) over the
            compact keys, 2048 * 8 columns per row.
  select    the same top-k (hopper.topk_indices) over the row's n compact columns. Compact column -> key index is
            monotone, so the output stays ascending with a -1 tail.
  check     rows whose answer is not fixed by the values alone are recomputed on the full path (point 3 below).

Why the set equals the full path's (finite inputs):
  1. Same values. A logit depends only on (q row, weight row, key bytes, key scale). DeepGEMM gives each (row, key)
     the same instructions wherever the key sits in the row and however the rows are scheduled. That is the one
     assumption: test_candidate_scoring_gpu checks it bitwise on the real kernels (compact logits equal the full
     logits at the candidate keys). If that check ever fails, the setting must stay off.
  2. Same keys. The compact row holds exactly the keys apply_candidate_mask keeps: candidate blocks, below the length.
  3. A unique answer, or the full path. When the k-th largest compact logit is strictly greater than every key left
     out, the values alone fix the top-k set, so any correct top-k returns it whatever its tie rule. Otherwise the
     row is recomputed on the full path: same kernel, mask and top-k as vllm_indexer, over the same rows in the same
     batch positions (decode: the whole call; prefill: the full path's own row chunks), with every settled row given
     length 0. "Otherwise" covers a tie that straddles the k-th value, a NaN, fewer than k candidate keys in a row
     that sees more keys (the full path would then pick -inf columns by its tie rule), a duplicate candidate block,
     and a candidate block at or past the row's end (the full mask's edge rule). A fallback row matches the full
     path when DeepSelect's choice among ties depends only on the row; test_candidate_scoring_gpu checks that with
     tie-heavy keys and with every row sent to the fallback.

Costs beyond the full path (measure before turning the setting on; kar/bench/standins_vllm_indexer.py times both):
  decode    the compact pool, 2048 * 8 * 132 B (2.2 MB) per row, built by the first consumer of a forward and kept
            for the other three: about 0.85 GB at 384 rows, held in the CUDA graph pool next to the full-width
            fallback logits (the full path allocates those too). Every call still launches the fallback kernels
            (DeepGEMM, mask, DeepSelect) over rows of length 0, which read and write no logits.
  prefill   one host sync per call (the indexer runs eagerly between graph regions; under capture there is none and
            every chunk runs the fallback); the fallback runs only for row chunks with an unsettled row. DeepGEMM's
            sm_90 MQA logits kernel likely scans each query block's union of key ranges, and compact rows have
            disjoint ranges, so a block may scan several rows' compact keys.
"""

from __future__ import annotations

import os
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from resin_models_cuda.deepseek_v41.cache import (
    FP8_INDEX_BLOCK,
    FP8_INDEX_BLOCK_BYTES,
    FP8_INDEX_BYTES,
)

ENV = "ARC_INDEXER_CANDIDATE_SCORING"
MIN_KEYS_ENV = "ARC_INDEXER_CANDIDATE_MIN_KEYS"
DEFAULT_MIN_KEYS = 131072
_VALUES_BYTES = FP8_INDEX_BLOCK * 128  # a 64-key block's FP8 values, then its 64 fp32 scales


# ---------------------------------------------------------------------------------------------- setting


def local_setting() -> int:
    """This process's ARC_INDEXER_CANDIDATE_SCORING: 1 on, 0 off (unset or "0"), -1 invalid."""
    return {"": 0, "0": 0, "1": 1}.get(os.environ.get(ENV, "0").strip(), -1)


def local_min_keys() -> int:
    """This process's ARC_INDEXER_CANDIDATE_MIN_KEYS (an integer in [0, 2^62)), or -1 when invalid. The bound keeps
    the value and its negation inside the int64 rank agreement, so no rank raises before the collective."""
    try:
        value = int(os.environ.get(MIN_KEYS_ENV, str(DEFAULT_MIN_KEYS)))
    except ValueError:
        return -1
    return value if 0 <= value < 1 << 62 else -1


# Set by the runner from its rank agreement (cuda.rank_invariant_settings); None until then (op tests read the env).
_agreed: tuple[bool, int] | None = None


def set_agreed(enabled: bool, min_keys: int) -> None:
    global _agreed
    _agreed = (bool(enabled), int(min_keys))


def settings() -> tuple[bool, int]:
    """(enabled, min_keys): the runner's agreed values, else this process's environment."""
    if _agreed is not None:
        return _agreed
    enabled, min_keys = local_setting(), local_min_keys()
    if enabled < 0 or min_keys < 0:
        raise ValueError(f"{ENV} must be 0 or 1 and {MIN_KEYS_ENV} a non-negative integer")
    return bool(enabled), min_keys


def applies(key_capacity: int) -> bool:
    """True when a CED consumer call over at most `key_capacity` keys per row takes the candidate path."""
    enabled, min_keys = settings()
    return enabled and key_capacity > min_keys


# ---------------------------------------------------------------------------------------------- plan


class CandidatePlan(NamedTuple):
    ordered: torch.Tensor  # [rows, blocks] int64: candidate blocks below the row's end, ascending, then -1
    keys: torch.Tensor  # [rows] int32: candidate keys below the row's end (compact columns in use)
    irregular: torch.Tensor  # [rows] bool: a duplicate block, or a block at or past the row's end
    width: int  # compact columns per row: blocks * block_size


def order_candidates(candidates: torch.Tensor, lengths: torch.Tensor, block_size: int) -> CandidatePlan:
    """candidates [rows, blocks] int32 block ids in any order (-1 = none), lengths [rows] visible keys per row."""
    blocks = candidates.long()
    end = lengths.long()[:, None]
    present = blocks >= 0
    inside = present & (blocks * block_size < end)
    last = torch.iinfo(torch.int64).max
    ordered = torch.where(inside, blocks, last).sort(-1).values
    duplicate = ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] != last)).any(-1)
    ordered = torch.where(ordered == last, -1, ordered)
    per_block = torch.where(ordered >= 0, (end - ordered * block_size).clamp(0, block_size), 0)
    irregular = duplicate | (present & ~inside).any(-1)
    return CandidatePlan(ordered, per_block.sum(-1).int(), irregular, candidates.shape[1] * block_size)


# ---------------------------------------------------------------------------------------------- gather


@triton.jit
def _gather_candidate_keys_kernel(
    cache_ptr, table_ptr, table_stride, ordered_ptr, ordered_stride, lengths_ptr, out_ptr, out_scale_ptr, row_keys,
    BLOCK_SIZE: tl.constexpr, KEYS: tl.constexpr, BLOCK_BYTES: tl.constexpr, VALUES_BYTES: tl.constexpr,
    TOKENS_PER_PAGE: tl.constexpr, BLOCKS_PER_PAGE: tl.constexpr, PAGED_OUT: tl.constexpr,
):
    """Row r's candidate keys, ascending, into compact key slots r * row_keys + j: the FP8 values and the fp32 scale
    of each key copied byte for byte from the 64-key FP8 index blocks. Key t of row r is in page
    table[r, t // TOKENS_PER_PAGE], block page * BLOCKS_PER_PAGE + (t % TOKENS_PER_PAGE) // 64, row t % 64: the
    64-key block table with (64, 1), the engine page table with (128 // ratio, blocks per page). PAGED_OUT writes
    64-key blocks in the cache's own layout, else contiguous [slots, 128] and [slots]."""
    row = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64) * KEYS + tl.arange(0, KEYS)
    block = tl.load(ordered_ptr + row * ordered_stride + j // BLOCK_SIZE, mask=j < row_keys, other=-1)
    t = block * BLOCK_SIZE + j % BLOCK_SIZE
    valid = (block >= 0) & (t < tl.load(lengths_ptr + row))
    page = tl.load(table_ptr + row * table_stride + t // TOKENS_PER_PAGE, mask=valid, other=0).to(tl.int64)
    base = cache_ptr + (page * BLOCKS_PER_PAGE + (t % TOKENS_PER_PAGE) // 64) * BLOCK_BYTES
    slot = t % 64
    cols = tl.arange(0, 128)
    values = tl.load(base[:, None] + slot[:, None] * 128 + cols[None, :], mask=valid[:, None])
    scales = tl.load((base + VALUES_BYTES + slot * 4).to(tl.pointer_type(tl.float32)), mask=valid)
    dst = row * row_keys + j
    if PAGED_OUT:
        out = out_ptr + (dst // 64) * BLOCK_BYTES
        tl.store(out[:, None] + (dst % 64)[:, None] * 128 + cols[None, :], values, mask=valid[:, None])
        tl.store((out + VALUES_BYTES + (dst % 64) * 4).to(tl.pointer_type(tl.float32)), scales, mask=valid)
    else:
        tl.store(out_ptr + dst[:, None] * 128 + cols[None, :], values, mask=valid[:, None])
        tl.store(out_scale_ptr + dst, scales, mask=valid)


def _launch_gather(blocks, table, plan, lengths, out, out_scale, paged, tokens_per_page, blocks_per_page):
    rows = plan.ordered.shape[0]
    if not rows:
        return
    if tokens_per_page % FP8_INDEX_BLOCK or tokens_per_page // FP8_INDEX_BLOCK > blocks_per_page:
        raise ValueError("a page must hold whole 64-key blocks, at most blocks_per_page of them")
    keys = 256  # compact key slots per program
    _gather_candidate_keys_kernel[(rows, triton.cdiv(plan.width, keys))](
        blocks, table, table.stride(0), plan.ordered, plan.ordered.stride(0), lengths, out, out_scale, plan.width,
        BLOCK_SIZE=plan.width // plan.ordered.shape[1], KEYS=keys, BLOCK_BYTES=FP8_INDEX_BLOCK_BYTES,
        VALUES_BYTES=_VALUES_BYTES, TOKENS_PER_PAGE=tokens_per_page, BLOCKS_PER_PAGE=blocks_per_page,
        PAGED_OUT=paged, num_warps=8)


def gather_paged(blocks, table, plan, lengths, *, tokens_per_page=FP8_INDEX_BLOCK, blocks_per_page=1):
    """Compact candidate keys as a 64-key FP8 index block pool [rows * width / 64, 64, 1, 132] (the layout of
    cache.index_blocks) and its block table [rows, width / 64] int32. table: the rows' 64-key block table
    (vllm_indexer.fp8_block_table) by default, or the engine page table with tokens_per_page = 128 // ratio and
    blocks_per_page = cache.index_blocks' per_page. Slots past a row's candidate keys are left unwritten."""
    if plan.width % FP8_INDEX_BLOCK:
        raise ValueError("compact rows must hold whole 64-key blocks")
    rows, per_row = plan.ordered.shape[0], plan.width // FP8_INDEX_BLOCK
    pool = torch.empty(rows * per_row, FP8_INDEX_BLOCK, 1, FP8_INDEX_BYTES, dtype=torch.uint8, device=table.device)
    _launch_gather(blocks, table, plan, lengths.int().contiguous(), pool, pool, True, tokens_per_page,
                   blocks_per_page)
    compact_table = torch.arange(rows * per_row, dtype=torch.int32, device=table.device).view(rows, per_row)
    return pool, compact_table


def gather_contiguous(blocks, table, plan, lengths, *, tokens_per_page=FP8_INDEX_BLOCK, blocks_per_page=1):
    """Compact candidate keys as contiguous FP8 rows [rows * width, 128] and fp32 scales [rows * width] (the layout
    of vllm_indexer.gather_fp8_index): row r's keys at r * width. table as in gather_paged. Slots past a row's keys
    are left unwritten."""
    slots = plan.ordered.shape[0] * plan.width
    k = torch.empty(slots, 128, dtype=torch.float8_e4m3fn, device=table.device)
    # DeepGEMM's sm_90 TMA reads the scales in 16 B units: keep the padded tail inside the allocation.
    k_scale = torch.empty(-(-slots // 4) * 4, dtype=torch.float32, device=table.device)[:slots]
    _launch_gather(blocks, table, plan, lengths.int().contiguous(), k.view(torch.uint8), k_scale, False,
                   tokens_per_page, blocks_per_page)
    return k, k_scale


# ---------------------------------------------------------------------------------------------- select


def unsettled_rows(logits, chosen, plan, lengths, topk):
    """Rows whose top-k set the compact values do not fix (module docstring, point 3): they take the full path.
    logits [rows, width] compact logits, chosen [rows, topk] compact columns (-1 tail), lengths: visible keys."""
    visible = torch.arange(logits.shape[1], device=logits.device)[None, :] < plan.keys[:, None]
    values = logits.float().masked_fill(~visible, float("-inf"))
    picked = chosen >= 0
    count = picked.sum(-1)
    kth = torch.where(picked, values.gather(1, chosen.clamp_min(0).long()), float("inf")).amin(-1)
    tie = (count == topk) & ((values >= kth[:, None]).sum(-1) > topk)
    short = (count < topk) & ((count != plan.keys) | (plan.keys < lengths))
    nan = (values != values).any(-1)
    return plan.irregular | tie | short | nan


def restore_indices(chosen, plan, block_size):
    """Compact columns -> key indices (ascending in, ascending out); -1 stays -1."""
    col = chosen.clamp_min(0).long()
    key = plan.ordered.gather(1, col // block_size) * block_size + col % block_size
    return torch.where(chosen >= 0, key, -1).to(torch.int32)


def _probe_overlap(name, got, ref):
    """ARC_DISCRETE_PROBE (eager only): per layer and context bucket, rows whose set equals the full path's and the
    share of the full path's keys this path also chose (the gate's top-k overlap metric; 1.0 when exact)."""
    from resin_models_cuda.deepseek_v41.hopper import _probe_add

    width = int(max(got.max(), ref.max())) + 2
    a = torch.zeros(got.shape[0], width, dtype=torch.bool, device=got.device)
    b = torch.zeros_like(a)
    a.scatter_(1, (got.long() + 1).clamp_min(0), True)
    b.scatter_(1, (ref.long() + 1).clamp_min(0), True)
    a, b = a[:, 1:], b[:, 1:]
    _probe_add(name, rows=got.shape[0], rows_identical=int((a == b).all(-1).sum()), shared=int((a & b).sum()),
               keys=int(b.sum()))


def _context_bucket(lengths):
    longest = int(lengths.max()) if lengths.numel() else 0
    return f"le{1 << max(longest - 1, 0).bit_length() >> 10}k"


def decode_select(q_fp8, weights, blocks, table, lengths, width, topk, candidates, block_size, runtime, *, layer=-1):
    """Candidate path of vllm_indexer.decode_select for a CED consumer: the same inputs (without the full-path
    schedule) and the same [rows, topk] int32 result. The ordered candidates, the compact pool and its schedule are
    built once per forward and shared by the consumers (same candidates, same index keys)."""
    import deep_gemm

    from resin_models_cuda.deepseek_v41 import vllm_indexer as V
    from resin_models_cuda.deepseek_v41.hopper import probe_enabled, topk_indices

    plan, pool, compact_table, compact_schedule = _decode_plan(blocks, table, lengths, candidates, block_size, runtime)
    logits = V.decode_scores(q_fp8, weights, pool, compact_table, plan.keys, compact_schedule, plan.width)
    chosen = topk_indices(logits, topk, plan.keys)
    unsettled = unsettled_rows(logits, chosen, plan, lengths, topk)
    # The full path for unsettled rows only: every other row has length 0 (no logits, mask writes or top-k work).
    fallback = torch.where(unsettled, lengths, 0).int()
    schedule = deep_gemm.get_paged_mqa_logits_metadata(fallback[:, None], FP8_INDEX_BLOCK, deep_gemm.get_num_sms())
    full = V.decode_scores(q_fp8, weights, blocks, table, fallback, schedule, width)
    V.apply_candidate_mask(full, None, fallback, candidates, block_size, skip_empty_rows=True)
    selected = torch.where(unsettled[:, None], topk_indices(full, topk, fallback),
                           restore_indices(chosen, plan, block_size))
    if probe_enabled():
        schedule = deep_gemm.get_paged_mqa_logits_metadata(lengths[:, None], FP8_INDEX_BLOCK, deep_gemm.get_num_sms())
        reference = V.decode_select(q_fp8, weights, blocks, table, lengths, schedule, width, topk,
                                    candidates=candidates, block_size=block_size)
        _probe_overlap(f"candidate_L{layer}_decode_{_context_bucket(lengths)}", selected, reference)
    return selected


def _decode_plan(blocks, table, lengths, candidates, block_size, runtime):
    """Per forward, in runtime["index_metadata"] (YOCO compaction discards it with the candidates' old rows)."""
    import deep_gemm

    shared = runtime.setdefault("index_metadata", {})
    key = ("candidate_plan", blocks.data_ptr())
    entry = shared.get(key)
    if entry is None or entry[0] is not candidates:
        plan = order_candidates(candidates, lengths, block_size)
        pool, compact_table = gather_paged(blocks, table, plan, lengths)
        schedule = deep_gemm.get_paged_mqa_logits_metadata(plan.keys[:, None], FP8_INDEX_BLOCK,
                                                           deep_gemm.get_num_sms())
        entry = shared[key] = (candidates, plan, pool, compact_table, schedule)
    return entry[1:]


def prefill_select(q_fp8, weights, k, k_scale, starts, lengths, keys, topk, candidates, block_size, blocks, table, *,
                   tokens_per_page=FP8_INDEX_BLOCK, blocks_per_page=1, budget_bytes=None, layer=-1):
    """Candidate path of vllm_indexer.prefill_select for a CED consumer chunk (no candidate output): the same inputs
    plus the index blocks and the rows' page table (gather_paged: the 64-key block table by default, or the engine
    page table with its tokens_per_page and blocks_per_page); the same [rows, topk] int32 result.

    Compact scoring goes in row groups sized to the prefill logits budget at 136 B per compact key (its 132 B and its
    fp32 logit). The fallback runs on vllm_indexer.prefill_select's own row chunks (same budget, same boundaries), so
    each fallback row sits where it sits on the full path. The prefill indexer runs eagerly between the breakable
    graph regions: one host sync per call finds the chunks with an unsettled row, and only those run. Under stream
    capture there is no sync and every chunk runs, its settled rows with length 0 (as decode_select does)."""
    import deep_gemm

    from resin_models_cuda.deepseek_v41 import vllm_indexer as V
    from resin_models_cuda.deepseek_v41.hopper import probe_enabled, topk_indices

    rows = q_fp8.shape[0]
    if not rows:
        return torch.full((0, topk), -1, dtype=torch.int32, device=q_fp8.device)
    budget = V.logits_budget_bytes() if budget_bytes is None else budget_bytes
    row_keys = candidates.shape[1] * block_size
    step = max(1, budget // (row_keys * (FP8_INDEX_BYTES + 4)))
    picked, unsettled = [], []
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        plan = order_candidates(candidates[r0:r1], lengths[r0:r1], block_size)
        ck, ck_scale = gather_contiguous(blocks, table[r0:r1], plan, lengths[r0:r1], tokens_per_page=tokens_per_page,
                                         blocks_per_page=blocks_per_page)
        compact_starts = torch.arange(r1 - r0, dtype=torch.int32, device=q_fp8.device) * row_keys
        logits = deep_gemm.fp8_fp4_mqa_logits((q_fp8[r0:r1], None), (ck, ck_scale), weights[r0:r1], compact_starts,
                                              compact_starts + plan.keys, row_keys)
        chosen = topk_indices(logits, topk, plan.keys)
        picked.append(restore_indices(chosen, plan, block_size))
        unsettled.append(unsettled_rows(logits, chosen, plan, lengths[r0:r1], topk))
    picked = picked[0] if len(picked) == 1 else torch.cat(picked)
    unsettled = unsettled[0] if len(unsettled) == 1 else torch.cat(unsettled)
    chunk = max(1, budget // 4 // max(1, k.shape[0]))  # vllm_indexer.prefill_select's row chunks
    bounds = [(r0, min(rows, r0 + chunk)) for r0 in range(0, rows, chunk)]
    if torch.cuda.is_current_stream_capturing():
        needed = [True] * len(bounds)
    else:
        needed = torch.stack([unsettled[r0:r1].any() for r0, r1 in bounds]).tolist()
    selected = []
    for (r0, r1), need in zip(bounds, needed):
        part = picked[r0:r1]
        if need:  # the full path for this chunk's unsettled rows; settled rows have length 0
            fallback = torch.where(unsettled[r0:r1], lengths[r0:r1], 0).int()
            full = deep_gemm.fp8_fp4_mqa_logits((q_fp8[r0:r1], None), (k, k_scale), weights[r0:r1], starts[r0:r1],
                                                starts[r0:r1] + fallback, keys)
            V.apply_candidate_mask(full, None, fallback, candidates[r0:r1], block_size, skip_empty_rows=True)
            part = torch.where(unsettled[r0:r1, None], topk_indices(full, topk, fallback), part)
        selected.append(part)
    selected = selected[0] if len(selected) == 1 else torch.cat(selected)
    if probe_enabled():
        reference = V.prefill_select(q_fp8, weights, k, k_scale, starts, lengths, keys, topk, candidates=candidates,
                                     block_size=block_size, budget_bytes=budget_bytes)
        _probe_overlap(f"candidate_L{layer}_prefill_{_context_bucket(lengths)}", selected, reference)
    return selected
