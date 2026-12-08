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


@pytest.mark.parametrize("split_v", [True, False])
def test_fused_verify_and_commit_matches_unfused(monkeypatch, split_v):
    monkeypatch.setenv("RESIN_QWEN4_GDN_PDL", "0")
    check_fused_verify_and_commit(_load_gdn_fused(), split_v=split_v)


def check_fused_verify_and_commit(module, *, split_v: bool = True, device=DEVICE):
    """Multi-layer T=3 verify + single-launch commit matches sequential unfused decode.

    Exercises accepted in {0, 1, 2}, cross-block destination/committed slots, and non-contiguous
    sliced pending buffers (allocating max_batch > B, slicing [:, :B]) as the runner does.
    """
    torch.manual_seed(7)
    tokens = 3
    max_batch = B + 2
    state_elems = LAYERS * HV * K * V
    conv_elems = LAYERS * CONV * (W - 1)
    states = (torch.randn(SLOTS, state_elems) * 0.1).to(device)
    conv_states = torch.randn(SLOTS, conv_elems).to(device, torch.bfloat16)
    source = torch.tensor([1, 2, 3], device=device)
    destination = torch.tensor([1, 6, 3], device=device)  # row 1 crosses state block on token 0
    committed = torch.tensor([1, 6, 4], device=device)  # row 2 crosses state block on commit
    accepted = torch.tensor([0, 1, 2], dtype=torch.long, device=device)

    pending_full = torch.empty((LAYERS, max_batch, tokens - 1, HV, K + V + 2), dtype=torch.float32, device=device)
    conv_pending_full = torch.empty((LAYERS, max_batch, tokens, CONV), dtype=torch.bfloat16, device=device)
    pool = RecurrentStatePool(
        states,
        source * state_elems,
        destination * state_elems,
        HV * K * V,
        convolution_states=conv_states,
        convolution_source=source * conv_elems,
        convolution_destination=destination * conv_elems,
        convolution_layer_stride=CONV * (W - 1),
        pending=pending_full[:, :B],
    )
    conv_pending = conv_pending_full[:, :B]

    state_view = states.view(SLOTS, LAYERS, HV, K, V)
    conv_view = conv_states.view(SLOTS, LAYERS, CONV, W - 1)
    kept = [0, 5, 7]
    untouched = (states[kept].clone(), conv_states[kept].clone())

    want_states = []
    want_windows = []
    for layer in range(LAYERS):
        proj = torch.randn(B, tokens, CONV + HV * V + 2 * HV).to(device, torch.bfloat16)
        conv_w = (torch.randn(CONV, 1, W) * 0.3).to(device, torch.bfloat16)
        A_log = (torch.rand(HV) * 2).to(device, torch.bfloat16)
        dt_bias = (torch.randn(HV) * 0.5).to(device, torch.bfloat16)
        norm_w = (1 + torch.randn(V) * 0.1).to(device, torch.bfloat16)

        # Sequential unfused reference across t = 0..tokens-1.
        ref_state = state_view[source, layer].clone()
        ref_win = conv_view[source, layer].clone()
        ref_outs = []
        ref_states_per_t = []
        ref_wins_per_t = []
        for t in range(tokens):
            ref_out, ref_state, ref_win = unfused(proj[:, t], conv_w, A_log, dt_bias, norm_w, ref_state, ref_win)
            ref_outs.append(ref_out)
            ref_states_per_t.append(ref_state.clone())
            ref_wins_per_t.append(ref_win.clone())
        want_out = torch.stack(ref_outs, dim=1)
        want_states.append(torch.stack([ref_states_per_t[int(accepted[r])][r] for r in range(B)], dim=0))
        want_windows.append(torch.stack([ref_wins_per_t[int(accepted[r])][r] for r in range(B)], dim=0))

        got_out = module.gdn_fused_verify(
            proj.reshape(B * tokens, -1),
            conv_w,
            A_log,
            dt_bias,
            norm_w,
            EPS,
            pool,
            layer,
            conv_pending[layer],
            batch=B,
            tokens=tokens,
            num_key_heads=H,
            num_value_heads=HV,
            key_dim=K,
            value_dim=V,
            split_v=split_v,
            block_v=min(32, V),
        )
        torch.testing.assert_close(got_out.float(), want_out.float(), atol=3e-2, rtol=3e-2)

    module.gdn_verify_commit(
        pool,
        conv_pending,
        LAYERS,
        pool.destination,
        committed * state_elems,
        committed * conv_elems,
        accepted,
        num_value_heads=HV,
        key_dim=K,
        value_dim=V,
        conv_dim=CONV,
        conv_width=W,
        block_v=min(32, V),
    )
    for layer in range(LAYERS):
        torch.testing.assert_close(state_view[committed, layer], want_states[layer], atol=2e-2, rtol=0)
        torch.testing.assert_close(conv_view[committed, layer], want_windows[layer], atol=0, rtol=0)
    torch.testing.assert_close(states[kept], untouched[0], atol=0, rtol=0)
    torch.testing.assert_close(conv_states[kept], untouched[1], atol=0, rtol=0)
