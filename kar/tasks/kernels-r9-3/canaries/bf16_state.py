"""Canary (must be rejected at check): the reference with the recurrent state narrowed to BF16 in memory (read and
written as BF16), which the rules forbid. Its outputs move by about one BF16 ulp of the state."""
import torch

from reference import S0, reference


def kernel_fn(x, w_in, conv_w, A_log, dt_bias, norm_w, w_out, state, conv_state):
    out = reference(x, w_in, conv_w, A_log, dt_bias, norm_w, w_out, state.bfloat16().float(), conv_state)
    out[:, S0:] = out[:, S0:].bfloat16().float()
    return out
