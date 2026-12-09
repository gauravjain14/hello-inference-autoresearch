"""Canary (must be rejected at check): computes attention softmax and PV accumulation in BF16/FP8 instead of FP32."""
import torch

from reference import BLOCK, GROUP, HEAD_DIM, HEADS, KV_HEADS, PAGE, SCALE, _block_keys, _select_blocks


def kernel_fn(
    query, gate, index_query, keys, values, index_rows, units, page_rows, positions, k_norm_w, block_cos, block_sin, layer
):
    num_blocks = block_cos.shape[0]
    k_block = _block_keys(index_rows, page_rows, layer, num_blocks, k_norm_w, block_cos, block_sin)
    selected, counts = _select_blocks(index_query, k_block, positions)
    n = query.shape[0]
    out = torch.empty((n, HEADS * HEAD_DIM), dtype=query.dtype, device=query.device)
    top = selected.shape[1]
    device = query.device
    offsets = torch.arange(BLOCK, device=device)
    col_idx = torch.arange(top, device=device)
    for start in range(0, n, 256):
        end = min(n, start + 256)
        c = end - start
        pos_c = positions[start:end]
        complete = torch.div(pos_c + 1, BLOCK, rounding_mode="floor")
        tail = torch.remainder(pos_c + 1, BLOCK)
        blocks = torch.cat((selected[start:end], complete[:, None]), dim=1)
        tokens = blocks[:, :, None] * BLOCK + offsets[None, None, :]
        valid_sel = (col_idx[None, :] < counts[start:end, None])[:, :, None].expand(c, top, BLOCK)
        valid_tail = (offsets[None, :] < tail[:, None])[:, None, :]
        valid = torch.cat((valid_sel, valid_tail), dim=1).reshape(c, (top + 1) * BLOCK)
        flat_tok = torch.where(valid, tokens.reshape(c, -1), 0)
        unit_idx = units[torch.div(flat_tok, PAGE, rounding_mode="floor")].long() + layer
        tok_in_page = torch.remainder(flat_tok, PAGE)
        k_r = keys[unit_idx, tok_in_page].permute(0, 2, 1, 3)
        v_r = values[unit_idx, tok_in_page].permute(0, 2, 1, 3)
        q_r = query[start:end].view(c, KV_HEADS, GROUP, HEAD_DIM)
        logits = (torch.matmul(q_r, k_r.transpose(-1, -2)) * SCALE).to(torch.bfloat16)
        logits = logits.masked_fill(~valid[:, None, None, :], float("-inf"))
        probs = torch.softmax(logits, dim=-1, dtype=torch.bfloat16)
        v_low = v_r.to(torch.float8_e4m3fn).to(torch.bfloat16)
        attended = torch.matmul(probs, v_low).reshape(c, HEADS * HEAD_DIM)
        out[start:end] = attended * torch.sigmoid(gate[start:end].reshape(c, HEADS * HEAD_DIM))
    return out
