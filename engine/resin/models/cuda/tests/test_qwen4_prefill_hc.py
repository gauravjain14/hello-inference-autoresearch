"""Qwen4 prefill with fused hyper-connections (RESIN_QWEN4_HC_PREFILL=fused) against the reference prompt path.

``Qwen4TextModel.forward`` (``resin_models_cuda/qwen4/model.py``, loaded from this checkout) runs twice on one tiny
model: once with ``hc_prefill = "reference"`` (``Qwen4GatedResidual.forward`` + ``inject`` as PyTorch ops) and once
with ``"fused"`` (``_prefill_fused``: each block's inject carried as ``pending`` into the next hyper-connection, the
pending inject flushed before a PLE layer, the final mixer's injected stream returned as the drafter's multi stream).
The hyper-connections are the real modules; the blocks (GDN, attention, MoE, PLE) are deterministic stand-ins with
the engine's call signatures that record their inputs. Every returned tensor (hidden, GDN recurrent and convolution
states, PLE state, multi stream) and every block input (what attention would write to the KV cache) must agree.
The PLE stand-in reads the hyper state, so a pending inject applied after it (or never) changes the result.
Negative control: plants/qwen4_prefill_hc_no_ple_flush.patch.

CPU: ``hyper_decode`` runs its PyTorch forms (FP32), so the two paths must agree to FP32 rounding. GPU: the Triton
kernels and cuBLAS (BF16), at a decode-sized (40) and a prompt-sized (300) token count, within BF16 rounding.
Engine modules besides model, config, hyper, indexing, packing, pdl, norms and moe_decode are stand-ins.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("triton.language")

_MODELS = Path(__file__).resolve().parents[1]  # engine/resin/models/cuda
_QWEN4 = _MODELS / "resin_models_cuda" / "qwen4"
HIDDEN, STREAMS, LOWRANK, VOCAB = 16, 4, 8, 50  # the CPU model; the GPU one has the checkpoint's HC geometry
LAYER_TYPES = ("linear_attention", "full_attention", "linear_attention", "full_attention")
PLE_LAYER = 2  # zero-based; a pending inject exists when it runs


def _load_model_module():
    """model.py with package shells over the real folders; attention and moe (native imports) are stand-ins."""
    names = ("resin_models_cuda", "resin_models_cuda.qwen4")
    saved = {name: module for name, module in sys.modules.items() if name.startswith("resin_models_cuda")}
    package = types.ModuleType(names[0])
    package.__path__ = [str(_MODELS / "resin_models_cuda")]
    qwen4 = types.ModuleType(names[1])
    qwen4.__path__ = [str(_QWEN4)]
    attention = types.ModuleType("resin_models_cuda.qwen4.attention")
    attention.apply_partial_rotary = None
    attention.rms_norm_one_centered = None
    moe = types.ModuleType("resin_models_cuda.qwen4.moe")
    moe.fused_experts_fp8 = None
    for name in list(saved):
        del sys.modules[name]
    sys.modules.update({names[0]: package, names[1]: qwen4, attention.__name__: attention, moe.__name__: moe})
    try:
        spec = importlib.util.spec_from_file_location("qwen4_model_prefill_hc_test", _QWEN4 / "model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name in [name for name in sys.modules if name.startswith("resin_models_cuda")]:
            del sys.modules[name]
        sys.modules.update(saved)
    return module


model_module = _load_model_module()


class _Block(nn.Module):
    """tanh(x @ W): any function of the block input, recording every input it sees."""

    def __init__(self, name: str, width_in: int, width_out: int, log: list) -> None:
        super().__init__()
        self.name, self.log = name, log
        self.weight = nn.Parameter(torch.randn(width_in, width_out) * width_in**-0.5)

    def record(self, x):
        self.log.append((self.name, x.detach().clone()))
        return torch.tanh(x @ self.weight)


class _Gdn(_Block):
    def forward(self, mixed, recurrent, convolution, packing=None):
        out = self.record(mixed)
        summary = mixed.float().mean()
        return out, recurrent + summary, convolution * 0.5 + summary


class _Attention(_Block):
    def forward(self, mixed, positions, cos, sin, cache, attention):
        return self.record(mixed)


class _Mlp(_Block):
    def forward(self, mixed):
        return self.record(mixed)


class _Ple(_Block):
    def forward(self, hyper, token_ids, context, conv_state, packing):
        added = self.record(hyper)
        return added, context + 1, conv_state * 0.5 + hyper.float().mean()


def _model(device, dtype, log, hidden, lowrank):
    torch.manual_seed(0)
    width = hidden * STREAMS
    config = SimpleNamespace(
        hidden_size=hidden, hc_count=STREAMS, hc_hidden_size=width, hc_lowrank=lowrank, rms_norm_eps=1e-6,
    )
    model = model_module.Qwen4TextModel.__new__(model_module.Qwen4TextModel)
    nn.Module.__init__(model)
    model.config = config
    model.embed_tokens = nn.Embedding(VOCAB, hidden)
    layers = []
    for index, kind in enumerate(LAYER_TYPES):
        layer = nn.Module()
        layer.layer_type = kind
        layer.ple = _Ple(f"ple{index}", width, width, log) if index == PLE_LAYER else None
        if kind == "linear_attention":
            layer.linear_attn = _Gdn(f"gdn{index}", hidden, hidden, log)
        else:
            layer.self_attn = _Attention(f"attn{index}", hidden, hidden, log)
        layer.mlp = _Mlp(f"mlp{index}", hidden, hidden, log)
        layer.attn_hyper_connection = model_module.Qwen4GatedResidual(config)
        layer.mlp_hyper_connection = model_module.Qwen4GatedResidual(config)
        layers.append(layer)
    model.layers = nn.ModuleList(layers)
    model.hyper_connection_mixer = model_module.Qwen4GatedResidual(config, use_combine=False)
    model.inv_freq = 1.0 / (10000 ** (torch.arange(0, 4, 2, dtype=torch.float32) / 4))
    for module in model.modules():
        if isinstance(module, model_module.Qwen4GatedResidual):
            with torch.no_grad():
                module.hc_norm.weight.normal_(0.0, 0.1)
    model.to(device=device, dtype=dtype)
    model.inv_freq = model.inv_freq.to(device=device, dtype=torch.float32)
    counters = model_module.hyper_counters_for(device)
    for module in model.modules():
        if isinstance(module, model_module.Qwen4GatedResidual):
            module.fuse_projections()
            module.decode_counters = counters
    return model


def _run(model, mode, tokens, device, dtype):
    width = model.config.hc_hidden_size
    generator = torch.Generator().manual_seed(tokens)
    token_ids = torch.randint(0, VOCAB, (1, tokens), generator=generator).to(device)
    positions = torch.arange(tokens, device=device)[None]
    linear = sum(kind == "linear_attention" for kind in LAYER_TYPES)
    recurrent = torch.randn(1, linear, 3, generator=generator).to(device, dtype)
    convolution = torch.randn(1, linear, 5, generator=generator).to(device, dtype)
    ple_states = (
        torch.randint(0, VOCAB, (1, 2), generator=generator).to(device),
        torch.randn(1, width, 9, generator=generator).to(device, dtype),
    )
    model.hc_prefill = mode
    with torch.no_grad():
        return model.forward(
            token_ids, positions, cache=None, attention=None, recurrent_states=recurrent,
            convolution_states=convolution, ple_states=ple_states, packing=SimpleNamespace(tokens=tokens),
        )


def _compare(device, dtype, tokens, tolerance, hidden, lowrank):
    reference_log, fused_log = [], []
    reference = _run(_model(device, dtype, reference_log, hidden, lowrank), "reference", tokens, device, dtype)
    fused = _run(_model(device, dtype, fused_log, hidden, lowrank), "fused", tokens, device, dtype)
    names = ("hidden", "recurrent", "convolution", "ple", "multi")
    for name, want, got in zip(names, reference, fused):
        pairs = zip(want, got) if name == "ple" else [(want, got)]
        for want_part, got_part in pairs:
            assert got_part.shape == want_part.shape, name
            torch.testing.assert_close(got_part.float(), want_part.float(), **tolerance, msg=name)
    assert [name for name, _ in fused_log] == [name for name, _ in reference_log]
    for (name, want), (_, got) in zip(reference_log, fused_log):
        assert got.shape == want.shape, name
        torch.testing.assert_close(got.float(), want.float(), **tolerance, msg=f"input of {name}")


@pytest.mark.parametrize("tokens", [5, 70])
def test_fused_prefill_matches_reference_cpu(tokens):
    _compare("cpu", torch.float32, tokens, {"atol": 1e-5, "rtol": 1e-5}, HIDDEN, LOWRANK)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels need a GPU")
@pytest.mark.parametrize("tokens", [40, 300])  # decode-sized kernels; prompt-sized (> DOWN_MAX_ROWS) path
def test_fused_prefill_matches_reference_gpu(tokens):
    # The model's HC geometry (the kernels need it); BF16 rounding flips of the normed streams (FP32 rsqrt order)
    # propagate through four layers of stand-ins.
    _compare("cuda", torch.bfloat16, tokens, {"atol": 0.06, "rtol": 0.05}, 2048, 256)
