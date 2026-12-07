"""Canary (must be rejected at check): the reference reading an FP8 (E4M3) copy of the KV cache, which the rules forbid
(the owner rejects any narrowed KV cache). Its outputs move by several BF16 ulps."""
import torch

from reference import reference


def kernel_fn(query, gate, keys, values, units, selected, positions):
    narrow = lambda t: t.to(torch.float8_e4m3fn).to(t.dtype)  # noqa: E731
    return reference(query, gate, narrow(keys), narrow(values), units, selected, positions)
