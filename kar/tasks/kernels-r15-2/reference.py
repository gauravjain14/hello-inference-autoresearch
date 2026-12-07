"""Qwen4 QSA sparse decode attention + sigmoid output gate, the engine's current op (one full-attention layer).

Engine source (Resin, this branch): qwen4/attention.py QsaSparseRun.run -> indexing.sparse_pages (CSR of 4-token
pages: the selected blocks, then the tail block) -> FlashInfer BatchDecodeWithPagedKVCacheWrapper (FA2, tensor-core
GQA, split-KV disabled, BF16 out), then qwen4/model.py Qwen4Attention.forward: output * torch.sigmoid(gate) on BF16
tensors. Same math and rounding points:

  tokens = [4j .. 4j+3 for j in selected[:min(complete, 512)]] + [4*complete .. p]      complete = (p+1)//4
  s      = (q_h . k_t) / 16                 (FP32; GQA: query head h reads KV head h // 8)
  o_h    = bf16(sum_t softmax(s)_t v_t)     (FP32 softmax and accumulation)
  out    = bf16(o * bf16(sigmoid(gate)))    [B, 16*256]

Written without host synchronization (kar times the baseline, which is this function, by CUDA-graph replay): every
row gathers 513 entries x 4 token slots and masks the slots it does not attend. exact() is the unrounded fp64 value.
"""
import numpy  # noqa: F401  (before torch: MKL threading layer vs libgomp, see geometry.py)
import torch

from geometry import BLOCK, DIM, HEADS, KV_HEADS, PAGE

SCALE = DIM ** -0.5


def _slots(selected, positions, tail_block=True):
    """(tokens [B, (top+1)*4] with 0 in unused slots, valid [B, (top+1)*4])."""
    rows, top = selected.shape
    reach = positions + 1
    complete = torch.div(reach, BLOCK, rounding_mode="floor")
    tail = torch.remainder(reach, BLOCK)
    count = complete.clamp(max=top)
    entry = torch.arange(top + 1, device=selected.device)
    padded = torch.cat((selected, torch.zeros_like(selected[:, :1])), dim=1)
    chosen = entry[None, :] < count[:, None]
    blocks = torch.where(chosen, padded, complete[:, None])
    offset = torch.arange(BLOCK, device=selected.device)
    valid = chosen[:, :, None] | (
        (entry[None, :, None] == count[:, None, None]) & (offset[None, None, :] < tail[:, None, None]) & tail_block
    )
    tokens = torch.where(valid, blocks[:, :, None] * BLOCK + offset, 0)
    return tokens.reshape(rows, -1), valid.reshape(rows, -1)


def _layer(query, gate, keys, values, units, selected, positions, dt, rnd, tail_block=True):
    rows = query.shape[0]
    group = HEADS // KV_HEADS
    tokens, valid = _slots(selected, positions, tail_block)
    unit = torch.gather(units, 1, tokens // PAGE)
    k = keys[unit, tokens % PAGE].to(dt)                       # [B, n, 2, 256]
    v = values[unit, tokens % PAGE].to(dt)
    q = query.to(dt).view(rows, KV_HEADS, group, DIM)
    s = torch.einsum("bhgd,bnhd->bhgn", q, k) * SCALE
    s = s.masked_fill(~valid[:, None, None, :], float("-inf"))
    p = s.softmax(-1)
    attended = rnd(torch.einsum("bhgn,bnhd->bhgd", p, v).reshape(rows, HEADS * DIM))
    return rnd(attended * rnd(torch.sigmoid(gate.reshape(rows, -1).to(dt))))


def reference(query, gate, keys, values, units, selected, positions):
    bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
    return _layer(query, gate, keys, values, units, selected, positions, torch.float32, bf).to(torch.bfloat16)


def exact(query, gate, keys, values, units, selected, positions):
    """fp64 with no rounding: the true value of the op on these BF16 inputs. (Rounding at the reference's own points
    made the reference bit-equal to it on most calls, and kar skips the error ratio when the reference's error is 0:
    init k-kernels-r15-2-4.)"""
    return _layer(query, gate, keys, values, units, selected, positions, torch.float64, lambda t: t)
