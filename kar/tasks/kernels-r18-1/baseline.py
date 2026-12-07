"""Baseline: the engine's current prefill op, unchanged (qwen4/model.py ``inject`` + ``Qwen4GatedResidual.forward``
as PyTorch ops on BF16 tensors: full-tensor FP32 copies for the grouped norm, two cuBLAS GEMMs for down and inject,
one for up, elementwise silu/sigmoid/mean launches; about 25 launches per call)."""
from reference import _torch_engine


def kernel_fn(hyper, output, w_prev, norm_w, projection, up_w):
    return _torch_engine(hyper, output, w_prev, norm_w, projection, up_w)
