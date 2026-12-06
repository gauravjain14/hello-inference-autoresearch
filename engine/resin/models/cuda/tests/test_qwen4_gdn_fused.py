"""CPU check of the fused Qwen4 GDN decode kernels (resin_models_cuda/qwen4/gdn_fused.py) in Triton's interpreter.

Checks the kernels against the unfused decode math (qwen3_5 conv step + gated delta rule + Qwen4GatedRMSNorm) on the
arena addressing the engine uses: a non-zero layer offset, one row whose destination slot differs from its source
slot (a decode crossing a state block), and an untouched slot. Interpreter mode must be on before Triton is
imported, so the check runs in a fresh Python process.
"""

import importlib.util
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton.language")

B, H, HV, K, V, W, LAYERS, LAYER, SLOTS = 3, 2, 4, 16, 16, 4, 2, 1, 8
CONV = 2 * H * K + HV * V
EPS = 1e-6


def test_fused_decode_in_triton_interpreter():
    script = (
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('gdn_checks', {str(Path(__file__))!r})\n"
        "checks = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(checks)\n"
        "checks.check_fused_decode_matches_unfused()\n"
    )
    env = {**os.environ, "TRITON_INTERPRET": "1", "RESIN_QWEN4_GDN_PDL": "0", "PYTHONPATH": os.pathsep.join(sys.path)}
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-6000:]


def _bf(t):
    return t.to(torch.bfloat16).float()


def unfused(proj, conv_w, A_log, dt_bias, norm_w, state, window):
    """The engine's unfused decode math on one step: (gated-normed core [B, HV*V], new state, new window)."""
    qkv, z, a, b = proj.float().split([CONV, HV * V, HV, HV], dim=-1)
    full = torch.cat((window.float(), qkv[:, :, None]), dim=-1)
    conv = _bf((full * conv_w.float()[:, 0][None]).sum(-1))
    mixed = _bf(F.silu(conv))
    q, k, v = mixed.split([H * K, H * K, HV * V], dim=-1)
    q = q.reshape(B, H, K).repeat_interleave(HV // H, dim=1)
    k = k.reshape(B, H, K).repeat_interleave(HV // H, dim=1)
    v = v.reshape(B, HV, V)
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * K**-0.5
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    beta = _bf(torch.sigmoid(b))
    g = -A_log.float().exp() * F.softplus(a + dt_bias.float())
    S = state * g.exp()[..., None, None]
    vn = (v - torch.einsum("bhkv,bhk->bhv", S, k)) * beta[..., None]
    S = S + k[..., :, None] * vn[..., None, :]
    core = torch.einsum("bhkv,bhk->bhv", S, q).to(torch.bfloat16)
    # Qwen4GatedRMSNorm.forward
    hidden = core.float()
    hidden = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + EPS)
    hidden = norm_w * hidden.to(torch.bfloat16)
    out = (hidden * torch.sigmoid(z.reshape(B, HV, V).float())).to(torch.bfloat16)
    return out.reshape(B, HV * V), S, full[..., 1:].to(torch.bfloat16)


@dataclass(frozen=True)
class RecurrentStatePool:
    """The fields of resin_models_cuda.qwen3_5.cache.RecurrentStatePool the fused decode reads (that module needs
    the engine's native build)."""

    states: torch.Tensor
    source: torch.Tensor
    destination: torch.Tensor
    layer_stride: int
    convolution_states: torch.Tensor
    convolution_source: torch.Tensor
    convolution_destination: torch.Tensor
    convolution_layer_stride: int

    def for_layer(self, linear_layer):
        return self.source, self.destination, linear_layer * self.layer_stride


def _load_gdn_fused():
    """Load gdn_fused.py by path: runs without the engine's native build."""
    path = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4" / "gdn_fused.py"
    spec = importlib.util.spec_from_file_location("qwen4_gdn_fused_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_fused_decode_matches_unfused():
    assert os.environ.get("TRITON_INTERPRET") == "1"
    gdn_fused_decode = _load_gdn_fused().gdn_fused_decode

    torch.manual_seed(0)
    state_elems = LAYERS * HV * K * V
    conv_elems = LAYERS * CONV * (W - 1)
    states = torch.randn(SLOTS, state_elems) * 0.1
    conv_states = torch.randn(SLOTS, conv_elems).to(torch.bfloat16)
    source = torch.tensor([1, 2, 3])
    destination = torch.tensor([1, 6, 3])  # row 1 crosses a state block
    pool = RecurrentStatePool(
        states,
        source * state_elems,
        destination * state_elems,
        HV * K * V,
        convolution_states=conv_states,
        convolution_source=source * conv_elems,
        convolution_destination=destination * conv_elems,
        convolution_layer_stride=CONV * (W - 1),
    )
    proj = torch.randn(B, CONV + HV * V + 2 * HV).to(torch.bfloat16)
    conv_w = (torch.randn(CONV, 1, W) * 0.3).to(torch.bfloat16)
    A_log = (torch.rand(HV) * 2).to(torch.bfloat16)
    dt_bias = (torch.randn(HV) * 0.5).to(torch.bfloat16)
    norm_w = (1 + torch.randn(V) * 0.1).to(torch.bfloat16)

    state_view = states.view(SLOTS, LAYERS, HV, K, V)
    conv_view = conv_states.view(SLOTS, LAYERS, CONV, W - 1)
    initial = state_view[source, LAYER].clone()
    window = conv_view[source, LAYER].clone()
    untouched = (states[[0, 4, 5, 7]].clone(), conv_states[[0, 4, 5, 7]].clone())
    other_layer = (state_view[:, 0].clone(), conv_view[:, 0].clone())
    want_out, want_state, want_window = unfused(proj, conv_w, A_log, dt_bias, norm_w, initial, window)

    out = gdn_fused_decode(
        proj, conv_w, A_log, dt_bias, norm_w, EPS, pool, LAYER,
        num_key_heads=H, num_value_heads=HV, key_dim=K, value_dim=V,
    )
    # The interpreter's FP32 -> BF16 casts do not round like the GPU's (one BF16 ulp of beta moved the state by up to
    # 0.0057 here); on an H200 at the model's shapes the same check measured state error <= 2.4e-7 and graph replay
    # equal to eager bit for bit (job j-kernels-r9-3-20, jobs/kernels-r9-3/gdn_check.py). A state written to the wrong
    # slot misses by the state's own size (~0.1).
    torch.testing.assert_close(out.float(), want_out.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(state_view[destination, LAYER], want_state, atol=2e-2, rtol=0)
    torch.testing.assert_close(conv_view[destination, LAYER], want_window, atol=0, rtol=0)
    # The crossing row's source slot keeps its old state and window.
    torch.testing.assert_close(state_view[2, LAYER], initial[1], atol=0, rtol=0)
    torch.testing.assert_close(conv_view[2, LAYER], window[1], atol=0, rtol=0)
    torch.testing.assert_close(states[[0, 4, 5, 7]], untouched[0], atol=0, rtol=0)
    torch.testing.assert_close(conv_states[[0, 4, 5, 7]], untouched[1], atol=0, rtol=0)
    torch.testing.assert_close(state_view[:, 0], other_layer[0], atol=0, rtol=0)
    torch.testing.assert_close(conv_view[:, 0], other_layer[1], atol=0, rtol=0)
