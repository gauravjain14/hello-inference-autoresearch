"""Speed-of-light op model (compulsory bytes and FLOPs) for one QSA prefill layer."""

HEADS = 16
KV_HEADS = 2
DIM = 256
INDEX_HEADS = 4
INDEX_DIM = 128
ROTARY = 64
BLOCK = 4
TOP = 512
DENSE_LIMIT = (TOP + 1) * BLOCK - 2


def _dims(context: int, seq_len: int):
    start_pos = max(context, DENSE_LIMIT + 1)
    end_pos = context + seq_len
    n = end_pos - start_pos
    nb = end_pos // BLOCK
    # Average complete blocks per query in [start_pos, end_pos - 1].
    c_start = (start_pos + 1) // BLOCK
    c_end = end_pos // BLOCK
    avg_complete = 0.5 * (c_start + c_end)
    return n, nb, avg_complete, end_pos


def min_bytes(context: int, seq_len: int):
    n, nb, _, end_pos = _dims(context, seq_len)
    # Compulsory reads:
    # - raw index keys: nb * 4 * 128 * 2 B + cos/sin: nb * 64 * 2 * 2 B
    # - index queries: n * 4 * 128 * 2 B
    # - attention queries + gate: 2 * n * 16 * 256 * 2 B
    # - full KV cache of the sequence (compulsory minimum if 100% shared across queries): 2 * end_pos * 2 * 256 * 2 B
    read = (
        nb * BLOCK * INDEX_DIM * 2
        + nb * ROTARY * 2 * 2
        + n * INDEX_HEADS * INDEX_DIM * 2
        + 2 * n * HEADS * DIM * 2
        + 2 * end_pos * KV_HEADS * DIM * 2
    )
    # Compulsory write: gated output [n, 16 * 256] BF16
    write = n * HEADS * DIM * 2
    return {"read": int(read), "write": int(write)}


def flops(context: int, seq_len: int):
    n, _, avg_complete, _ = _dims(context, seq_len)
    # Causal scoring FLOPs (BF16 TC): 2 * n * avg_complete * H_idx * D_idx
    score_flops = 2.0 * n * avg_complete * INDEX_HEADS * INDEX_DIM
    # Sparse attention FLOPs (QK^T + PV, BF16 TC): 4 * n * (TOP * BLOCK) * HEADS * DIM
    attn_flops = 4.0 * n * (TOP * BLOCK) * HEADS * DIM
    return {"bf16_tc": int(score_flops + attn_flops)}
