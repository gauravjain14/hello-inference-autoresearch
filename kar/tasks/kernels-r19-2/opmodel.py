"""Compulsory bytes and FLOPs per layer call for Qwen4 QSA prefill."""
HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
IDX_HEADS, IDX_DIM, BLOCK, TOP_BLOCKS = 4, 128, 4, 512


def min_bytes(n_queries, context, overlap="realistic"):
    total_tokens = context + n_queries
    num_blocks = total_tokens // BLOCK
    q_bytes = 2 * n_queries * HEADS * HEAD_DIM
    g_bytes = 2 * n_queries * HEADS * HEAD_DIM
    iq_bytes = 2 * n_queries * IDX_HEADS * IDX_DIM
    kv_bytes = 2 * total_tokens * 2 * KV_HEADS * HEAD_DIM
    ik_bytes = 2 * (num_blocks * BLOCK) * IDX_DIM
    out_bytes = 2 * n_queries * HEADS * HEAD_DIM
    return {"read": q_bytes + g_bytes + iq_bytes + kv_bytes + ik_bytes, "write": out_bytes}


def flops(n_queries, context, overlap="realistic"):
    idx_pairs = 0
    attn_pairs = 0
    for p in range(context, context + n_queries):
        reach = p + 1
        comp = reach // BLOCK
        tail = reach % BLOCK
        idx_pairs += comp
        attn_pairs += min(comp, TOP_BLOCKS) * BLOCK + tail
    tc_idx = 2 * idx_pairs * IDX_HEADS * IDX_DIM
    tc_attn = 4 * attn_pairs * HEADS * HEAD_DIM
    fp32 = idx_pairs * (IDX_HEADS + 2) + attn_pairs * HEADS * 6
    return {"tc_bf16": tc_idx + tc_attn, "fp32": fp32}
