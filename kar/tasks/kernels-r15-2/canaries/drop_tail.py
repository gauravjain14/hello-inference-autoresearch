"""Canary (must be rejected at check): attends only the selected blocks and skips the tail block (the current token
and the up to 3 tokens before it that do not yet fill a block). Rows with no complete block attend nothing (NaN)."""
import torch

from reference import _layer


def kernel_fn(query, gate, keys, values, units, selected, positions):
    bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
    out = _layer(query, gate, keys, values, units, selected, positions, torch.float32, bf, tail_block=False)
    return out.to(torch.bfloat16)
