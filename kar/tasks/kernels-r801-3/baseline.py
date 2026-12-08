"""Baseline: the engine's current QSA prefill op (reference.py:reference)."""
from reference import reference


def kernel_fn(
    query,
    gate,
    index_query,
    keys,
    values,
    index_rows,
    page_rows,
    units,
    positions,
    norm_weight,
    block_cos,
    block_sin,
):
    return reference(
        query,
        gate,
        index_query,
        keys,
        values,
        index_rows,
        page_rows,
        units,
        positions,
        norm_weight,
        block_cos,
        block_sin,
    )
