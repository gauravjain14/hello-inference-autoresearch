"""The K2 Hopper stand-in (engine/resin .../deepseek_v41/hopper.py, `hopper_paged_index`) wrapped to the kar task's
kernel_fn signature, so it is timed and checked on exactly the task's inputs. Runs in the engine image (torch 2.15,
TileLang, Triton); use with run_bench.py, e.g. `run_bench.py TASK standins_k2:k2_standin_fp32 out.json`.

What it runs, as the engine does today:
  index query  torch `rope_tail` (two rounded fp32 products, then a rounded add/sub; the task's rule is the checkpoint's
               fused multiply-add, so a few BF16 q values per million differ: see DESCRIPTION.md), then the TileLang
               `fp4_act_quant(..., 32, inplace=True)` fake quant;
  logits       the Triton `fp4_paged_mqa_logits` writing a dense [rows, capacity] logits buffer (BF16 by default, fp32
               on request; capacity = the block table's span rounded up to 1024, >= 16384 for the C1 source, as
               hopper_paged_index sizes it); CED consumers then `candidate_mask` it;
  top-k        `topk_indices` (DeepSelect when installed) for the top-512; the source also runs `candidate_block_max`
               (TileLang, BF16 only) + top-2048 over the block scores (a torch block max for the fp32 variant).
The stand-in's time therefore includes writing and re-reading the dense logits buffer that the task's kernel removes.
The adapter then gathers the selected scores and sorts them descending (rows x 512 / 2048 values: small next to the
rest) to produce the task's outputs: fp32, -inf -> the sentinel finfo(float32).min, +inf -> finfo(float32).max.
Indices come from the engine's own selection; with ties the values are the same whichever index wins.
"""
import torch
import torch.nn.functional as F

SENTINEL = torch.finfo(torch.float32).min
BIG = torch.finfo(torch.float32).max
CAND_BLOCK, TOPK, TOPK_BLOCKS = 8, 512, 2048
_TORCH_TOPK = set()            # (dtype, k) where DeepSelect raised on the eager warm-up: use the engine's torch path


def _select(scores, k, end):
    from resin_models_cuda.deepseek_v41.hopper import topk_indices, topk_indices_torch

    key = (scores.dtype, k)
    if key not in _TORCH_TOPK:
        try:
            return topk_indices(scores, k, end)
        except Exception:  # noqa: BLE001  (e.g. a DeepSelect build without this dtype / k)
            _TORCH_TOPK.add(key)
    return topk_indices_torch(scores, k, end)


def _values(scores, idx, k):
    if idx.shape[1] < k:
        idx = F.pad(idx, (0, k - idx.shape[1]), value=-1)
    v = scores.gather(1, idx.clamp_min(0).long()).float()
    v = torch.where(idx >= 0, v, float("-inf")).sort(-1, descending=True).values
    return v.masked_fill(v == float("inf"), BIG).masked_fill(v == float("-inf"), SENTINEL)


def _standin(q, positions, cos_sin, weights, index_cache, block_table, lengths, next_n, source, candidates, out_dtype):
    from resin_models_cuda.deepseek_v41.hopper import candidate_mask, fp4_paged_mqa_logits, rope_tail
    from resin_models_cuda.deepseek_v41.kernels import fp4_act_quant

    qi = q.clone()
    rope_tail(qi, positions, cos_sin)
    fp4_act_quant(qi.view(-1, qi.shape[-1]), 32, inplace=True)          # reference: FP4 fake quant, UE8M0 block 32
    ced = candidates.shape[1] > 0
    source = bool(source) and not ced
    width = max(-(-(block_table.shape[1] * index_cache.shape[1]) // 1024) * 1024, TOPK)   # static: no host sync
    if source:
        width = max(width, TOPK_BLOCKS * CAND_BLOCK)
    scores = fp4_paged_mqa_logits(qi, weights.bfloat16(), index_cache, block_table, lengths, width,
                                  out_dtype=out_dtype)
    if ced:
        scores = candidate_mask(scores, candidates, CAND_BLOCK)
    top = _values(scores, _select(scores, TOPK, lengths), TOPK)
    if not source:
        return top
    if out_dtype == torch.bfloat16:
        from resin_models_cuda.deepseek_v41.upstream.candidate_blocks import candidate_block_max

        blocks, valid_blocks = candidate_block_max(scores, lengths, CAND_BLOCK)
    else:                                                               # candidate_block_max asserts BF16 logits
        blocks = F.pad(scores, (0, -width % CAND_BLOCK), value=float("-inf")).unflatten(1, (-1, CAND_BLOCK)).amax(-1)
        valid_blocks = ((lengths + CAND_BLOCK - 1) // CAND_BLOCK).int()
        last = valid_blocks.long()[:, None] - 1
        blocks = torch.where(torch.arange(blocks.shape[1], device=q.device)[None] == last, float("inf"), blocks)
    return torch.cat((top, _values(blocks, _select(blocks, TOPK_BLOCKS, valid_blocks), TOPK_BLOCKS)), 1)


def k2_standin_bf16(q, positions, cos_sin, weights, index_cache, block_table, lengths, next_n, source, candidates):
    """The engine today: BF16 logits (fp4_paged_mqa_logits' default); selected values returned as fp32."""
    return _standin(q, positions, cos_sin, weights, index_cache, block_table, lengths, next_n, source, candidates,
                    torch.bfloat16)


def k2_standin_fp32(q, positions, cos_sin, weights, index_cache, block_table, lengths, next_n, source, candidates):
    """The same stand-in with fp32 logits (out_dtype=torch.float32)."""
    return _standin(q, positions, cos_sin, weights, index_cache, block_table, lengths, next_n, source, candidates,
                    torch.float32)
