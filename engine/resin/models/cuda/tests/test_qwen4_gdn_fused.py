"""The fused Qwen4 GDN decode kernels (resin_models_cuda/qwen4/gdn_fused.py) against the unfused decode math.

The unfused math is qwen3_5's conv step + gated delta rule + Qwen4GatedRMSNorm. The check runs on the arena
addressing the engine uses: a non-zero layer offset, one row whose destination slot differs from its source slot (a
decode crossing a state block), and untouched slots. With CUDA the kernels run on the GPU; on a CPU-only host they
run in Triton's interpreter, which must be on before Triton is imported (Triton's own jit functions such as
tl.sigmoid are decorated at import), so this module turns it on when it is the first to import Triton there.
"""

import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

CUDA = torch.cuda.is_available()
if not CUDA and "triton" not in sys.modules:
    os.environ.setdefault("TRITON_INTERPRET", "1")
pytest.importorskip("triton.language")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if CUDA and not INTERPRET else "cpu"
pytestmark = pytest.mark.skipif(
    not (CUDA or INTERPRET), reason="CUDA, or a CPU process where this module imports Triton first"
)

B, H, HV, K, V, W, LAYERS, LAYER, SLOTS = 3, 2, 4, 16, 16, 4, 2, 1, 8
CONV = 2 * H * K + HV * V
EPS = 1e-6


def test_fused_decode_matches_unfused(monkeypatch):
    monkeypatch.setenv("RESIN_QWEN4_GDN_PDL", "0")
    check_fused_decode_matches_unfused(_load_gdn_fused())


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
    pending: torch.Tensor | None = None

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


def check_fused_decode_matches_unfused(module, device=DEVICE):
    gdn_fused_decode = module.gdn_fused_decode

    torch.manual_seed(0)
    state_elems = LAYERS * HV * K * V
    conv_elems = LAYERS * CONV * (W - 1)
    states = (torch.randn(SLOTS, state_elems) * 0.1).to(device)
    conv_states = torch.randn(SLOTS, conv_elems).to(device, torch.bfloat16)
    source = torch.tensor([1, 2, 3], device=device)
    destination = torch.tensor([1, 6, 3], device=device)  # row 1 crosses a state block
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
    proj = torch.randn(B, CONV + HV * V + 2 * HV).to(device, torch.bfloat16)
    conv_w = (torch.randn(CONV, 1, W) * 0.3).to(device, torch.bfloat16)
    A_log = (torch.rand(HV) * 2).to(device, torch.bfloat16)
    dt_bias = (torch.randn(HV) * 0.5).to(device, torch.bfloat16)
    norm_w = (1 + torch.randn(V) * 0.1).to(device, torch.bfloat16)

    state_view = states.view(SLOTS, LAYERS, HV, K, V)
    conv_view = conv_states.view(SLOTS, LAYERS, CONV, W - 1)
    initial = state_view[source, LAYER].clone()
    window = conv_view[source, LAYER].clone()
    kept = [0, 2, 4, 5, 7]  # slot 2 is row 1's source: it keeps its state and window
    untouched = (states[kept].clone(), conv_states[kept].clone())
    other_layer = (state_view[:, 0].clone(), conv_view[:, 0].clone())
    want_out, want_state, want_window = unfused(proj, conv_w, A_log, dt_bias, norm_w, initial, window)

    out = gdn_fused_decode(
        proj, conv_w, A_log, dt_bias, norm_w, EPS, pool, LAYER,
        num_key_heads=H, num_value_heads=HV, key_dim=K, value_dim=V,
    )
    # The interpreter's FP32 -> BF16 casts do not round like the GPU's (one BF16 ulp of beta moved the state by up to
    # 0.0057 there); on an H200 at the model's shapes the kernels measured state error <= 2.4e-7 and graph replay
    # equal to eager bit for bit (job j-kernels-r9-3-20, jobs/kernels-r9-3/gdn_check.py). A state written to the
    # wrong slot misses by the state's own size (~0.1) and changes a kept slot exactly.
    torch.testing.assert_close(out.float(), want_out.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(state_view[destination, LAYER], want_state, atol=2e-2, rtol=0)
    torch.testing.assert_close(conv_view[destination, LAYER], want_window, atol=0, rtol=0)
    torch.testing.assert_close(states[kept], untouched[0], atol=0, rtol=0)
    torch.testing.assert_close(conv_states[kept], untouched[1], atol=0, rtol=0)
    torch.testing.assert_close(state_view[:, 0], other_layer[0], atol=0, rtol=0)
    torch.testing.assert_close(conv_view[:, 0], other_layer[1], atol=0, rtol=0)


@pytest.mark.parametrize("bv", [None, 8], ids=["v_tiles_1", "v_tiles_2"])
def test_fused_verify_and_commit_matches_unfused(monkeypatch, bv):
    """Multi-token ``gdn_fused_verify`` + 2-launch ``gdn_fused_commit`` across accepted=0,1,k and V_TILES=1,2."""
    monkeypatch.setenv("RESIN_QWEN4_GDN_PDL", "0")
    module = _load_gdn_fused()
    device = DEVICE
    torch.manual_seed(7)
    T = 4
    k = T - 1
    state_elems = LAYERS * HV * K * V
    conv_elems = LAYERS * CONV * (W - 1)
    states = (torch.randn(SLOTS, state_elems) * 0.1).to(device)
    conv_states = torch.randn(SLOTS, conv_elems).to(device, torch.bfloat16)
    source = torch.tensor([1, 2, 3], device=device)
    destination = torch.tensor([1, 5, 3], device=device)
    committed = torch.tensor([1, 6, 7], device=device)
    accepted = torch.tensor([0, 1, k], dtype=torch.long, device=device)
    pending = torch.empty((LAYERS, B, k, HV, K + V + 2), dtype=torch.float32, device=device)
    pool = RecurrentStatePool(
        states,
        source * state_elems,
        destination * state_elems,
        HV * K * V,
        convolution_states=conv_states,
        convolution_source=source * conv_elems,
        convolution_destination=destination * conv_elems,
        convolution_layer_stride=CONV * (W - 1),
        pending=pending,
    )
    projs = [torch.randn(B, T, CONV + HV * V + 2 * HV).to(device, torch.bfloat16) for _ in range(LAYERS)]
    conv_ws = [(torch.randn(CONV, 1, W) * 0.3).to(device, torch.bfloat16) for _ in range(LAYERS)]
    a_logs = [(torch.rand(HV) * 2).to(device, torch.bfloat16) for _ in range(LAYERS)]
    dt_biases = [(torch.randn(HV) * 0.5).to(device, torch.bfloat16) for _ in range(LAYERS)]
    norm_ws = [(1 + torch.randn(V) * 0.1).to(device, torch.bfloat16) for _ in range(LAYERS)]

    state_view = states.view(SLOTS, LAYERS, HV, K, V)
    conv_view = conv_states.view(SLOTS, LAYERS, CONV, W - 1)
    kept = [0, 2, 4]
    untouched = (states[kept].clone(), conv_states[kept].clone())

    # Reference step-by-step rollout per layer
    want_outs = []
    want_states = []
    want_windows = []
    for layer in range(LAYERS):
        S = state_view[source, layer].clone()
        win = conv_view[source, layer].clone()
        layer_outs, layer_S, layer_win = [], [], []
        for t in range(T):
            o_t, S, win = unfused(projs[layer][:, t], conv_ws[layer], a_logs[layer], dt_biases[layer], norm_ws[layer], S, win)
            layer_outs.append(o_t)
            layer_S.append(S.clone())
            layer_win.append(win.clone())
        want_outs.append(torch.stack(layer_outs, dim=1))
        want_states.append(torch.stack([layer_S[int(accepted[b])][b] for b in range(B)], dim=0))
        want_windows.append(torch.stack([layer_win[int(accepted[b])][b] for b in range(B)], dim=0))

    counters = module.counters_for(device)
    windows = torch.empty((B, LAYERS, CONV, (W - 1) + T), dtype=torch.bfloat16, device=device)
    got_outs = []
    for layer in range(LAYERS):
        got_outs.append(
            module.gdn_fused_verify(
                projs[layer],
                conv_ws[layer],
                a_logs[layer],
                dt_biases[layer],
                norm_ws[layer],
                EPS,
                pool,
                layer,
                windows[:, layer],
                num_key_heads=H,
                num_value_heads=HV,
                key_dim=K,
                value_dim=V,
                counters=counters,
                bv=bv,
            )
        )
    assert bool((counters == 0).all().item())
    module.gdn_fused_commit(
        pool,
        LAYERS,
        destination * state_elems,
        committed * state_elems,
        committed * conv_elems,
        windows,
        accepted,
        num_value_heads=HV,
        key_dim=K,
        value_dim=V,
        block_v=bv,
    )
    out_atol = 0.25 if INTERPRET else 2e-2
    out_rtol = 0.1 if INTERPRET else 2e-2
    state_atol = 0.1 if INTERPRET else 1e-4
    for layer in range(LAYERS):
        torch.testing.assert_close(got_outs[layer].float(), want_outs[layer].float(), atol=out_atol, rtol=out_rtol)
        torch.testing.assert_close(state_view[committed, layer], want_states[layer], atol=state_atol, rtol=0)
        torch.testing.assert_close(conv_view[committed, layer], want_windows[layer], atol=0, rtol=0)
    torch.testing.assert_close(states[kept], untouched[0], atol=0, rtol=0)
    torch.testing.assert_close(conv_states[kept], untouched[1], atol=0, rtol=0)

    # Input validation on gdn_fused_commit (block_v and contiguous window tail stride).
    with pytest.raises(ValueError, match="block_v"):
        module.gdn_fused_commit(
            pool, LAYERS, destination * state_elems, committed * state_elems, committed * conv_elems,
            windows, accepted, num_value_heads=HV, key_dim=K, value_dim=V, block_v=32,
        )
    with pytest.raises(ValueError, match="windows"):
        module.gdn_fused_commit(
            pool, LAYERS, destination * state_elems, committed * state_elems, committed * conv_elems,
            windows.transpose(2, 3), accepted, num_value_heads=HV, key_dim=K, value_dim=V,
        )
