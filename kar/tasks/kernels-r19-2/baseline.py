"""Baseline: the engine's current QSA prefill math (block_keys + FP32 select_blocks + gathered attention + sigmoid_gate)."""
from reference import reference


def kernel_fn(
    query, gate, index_query, keys, values, index_rows, units, page_rows, positions, k_norm_w, block_cos, block_sin, layer
):
    return reference(
        query, gate, index_query, keys, values, index_rows, units, page_rows, positions, k_norm_w, block_cos, block_sin, layer
    )
