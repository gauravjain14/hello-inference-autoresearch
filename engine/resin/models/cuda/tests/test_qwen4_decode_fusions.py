"""CPU Triton-interpreter and contract tests for Qwen4 decode-boundary fusions.

Covers the KV-cache and captured-graph shared-counter contracts added in:
- ``qwen4/gdn_fused.py``: V-tiled ``_recurrence_norm_kernel`` shared counters reset to zero
  across repeated calls, and ``pdl_enabled()`` fallback to ``RESIN_QWEN4_DECODE_PDL``.
- ``qwen4/norms.py``: ``fused_qkv_idx_norm_rope_kv_store`` across ``TARGET_GROUP`` (shift=0),
  ``MTP_GROUP`` (shift=1), packed multi-row prefill (``token_rows``), out-of-lease negative
  positions, and empty page-table rejection.
- ``qwen4/hyper.py``: B=1 ``_down_b1_kernel`` shared counter reuse and exact output.
- ``qwen4/ple.py``: ``ple_decode_ngram_lookup`` and ``ple_decode_fused`` across in-place
  and cross-slot state updates, pending inject, EOS boundaries, and untouched slots.
- ``qwen4/qsa_scores.py``: persistent ``fill_invalid=False`` / ``align_stride=4`` tile loop
  in ``_block_scores_kernel`` (including partial/empty complete blocks and ``shift=0/1``)
  and ``select_from_scores`` radix dispatch contract.
"""

import importlib.util
import math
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

_Q4 = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"qwen4_r27_{name}_under_test", _Q4 / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


@dataclass(frozen=True)
class _FakePool:
    states: torch.Tensor
    source: torch.Tensor
    destination: torch.Tensor
    layer_stride: int
    convolution_states: torch.Tensor
    convolution_source: torch.Tensor
    convolution_destination: torch.Tensor
    convolution_layer_stride: int

    def for_layer(self, linear_layer: int):
        return self.source, self.destination, linear_layer * self.layer_stride


def test_gdn_pdl_switch_and_vtiled_shared_counters(monkeypatch):
    gdn = _load("gdn_fused")

    # PDL switch follows RESIN_QWEN4_DECODE_PDL when RESIN_QWEN4_GDN_PDL is unset,
    # respects explicit RESIN_QWEN4_GDN_PDL override, and rejects unknown values.
    monkeypatch.delenv("RESIN_QWEN4_GDN_PDL", raising=False)
    monkeypatch.delenv("RESIN_QWEN4_DECODE_PDL", raising=False)
    assert gdn.pdl_enabled() is False
    if gdn.HAS_GDC:
        monkeypatch.setenv("RESIN_QWEN4_DECODE_PDL", "1")
        assert gdn.pdl_enabled() is True
        monkeypatch.setenv("RESIN_QWEN4_GDN_PDL", "0")
        assert gdn.pdl_enabled() is False
    monkeypatch.setenv("RESIN_QWEN4_GDN_PDL", "yes")
    with pytest.raises(ValueError, match="RESIN_QWEN4_GDN_PDL"):
        gdn.pdl_enabled()

    # Run V-tiled gdn_fused_decode (V_TILES=2, bv=8) twice sharing one counters buffer:
    # if the last-arriving CTA leaks counters (forgets to reset to 0), the second call
    # skips the Gated RMSNorm epilogue and leaves garbage in out.
    monkeypatch.setenv("RESIN_QWEN4_GDN_PDL", "0")
    B, H, HV, K, V, W, LAYERS, LAYER, SLOTS = 2, 2, 4, 16, 16, 4, 2, 1, 6
    CONV = 2 * H * K + HV * V
    EPS = 1e-6
    torch.manual_seed(7)
    state_elems = LAYERS * HV * K * V
    conv_elems = LAYERS * CONV * (W - 1)
    states = (torch.randn(SLOTS, state_elems) * 0.1).to(DEVICE)
    conv_states = torch.randn(SLOTS, conv_elems).to(DEVICE, torch.bfloat16)
    source = torch.tensor([1, 2], device=DEVICE)
    destination = torch.tensor([1, 4], device=DEVICE)
    pool = _FakePool(
        states,
        source * state_elems,
        destination * state_elems,
        HV * K * V,
        conv_states,
        source * conv_elems,
        destination * conv_elems,
        CONV * (W - 1),
    )
    proj = torch.randn(B, CONV + HV * V + 2 * HV).to(DEVICE, torch.bfloat16)
    conv_w = (torch.randn(CONV, 1, W) * 0.3).to(DEVICE, torch.bfloat16)
    A_log = (torch.rand(HV) * 2).to(DEVICE, torch.bfloat16)
    dt_bias = (torch.randn(HV) * 0.5).to(DEVICE, torch.bfloat16)
    norm_w = (1.0 + torch.randn(V) * 0.1).to(DEVICE, torch.bfloat16)

    counters = gdn.counters_for(DEVICE)
    # Call 1 (vtiled bv=8) vs single-tile reference (bv=16) on identical initial state.
    states_ref = states.clone()
    conv_ref = conv_states.clone()
    pool_ref = _FakePool(
        states_ref,
        source * state_elems,
        destination * state_elems,
        HV * K * V,
        conv_ref,
        source * conv_elems,
        destination * conv_elems,
        CONV * (W - 1),
    )
    out_ref_1 = gdn.gdn_fused_decode(
        proj, conv_w, A_log, dt_bias, norm_w, EPS, pool_ref, LAYER,
        num_key_heads=H, num_value_heads=HV, key_dim=K, value_dim=V, bv=V,
    )
    out_vt_1 = gdn.gdn_fused_decode(
        proj, conv_w, A_log, dt_bias, norm_w, EPS, pool, LAYER,
        num_key_heads=H, num_value_heads=HV, key_dim=K, value_dim=V,
        counters=counters, bv=V // 2,
    )
    assert int(counters.abs().sum()) == 0, "V-tiled GDN counters leaked after first call"
    torch.testing.assert_close(out_vt_1.float(), out_ref_1.float(), atol=1e-2, rtol=1e-2)

    # Call 2 reusing the exact same counters buffer (as captured CUDA graphs do across 30 layers).
    out_ref_2 = gdn.gdn_fused_decode(
        proj, conv_w, A_log, dt_bias, norm_w, EPS, pool_ref, LAYER,
        num_key_heads=H, num_value_heads=HV, key_dim=K, value_dim=V, bv=V,
    )
    out_vt_2 = gdn.gdn_fused_decode(
        proj, conv_w, A_log, dt_bias, norm_w, EPS, pool, LAYER,
        num_key_heads=H, num_value_heads=HV, key_dim=K, value_dim=V,
        counters=counters, bv=V // 2,
    )
    assert int(counters.abs().sum()) == 0, "V-tiled GDN counters leaked after second call"
    torch.testing.assert_close(out_vt_2.float(), out_ref_2.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(states, states_ref, atol=1e-4, rtol=0)
    torch.testing.assert_close(conv_states, conv_ref, atol=0, rtol=0)


@dataclass
class _Group:
    slab_ids: torch.Tensor
    slotnums: torch.Tensor
    first_blocks: torch.Tensor
    live_state: bool = False


@dataclass
class _Geom:
    full_layers: int
    index_units: int
    kv_heads: int
    head_dim: int
    index_dim: int
    slab_units: int
    block_units: int
    unit_elements: int
    mtp_blocks_per_slab: int
    mtp_block_elements: int


class _FakeQsaCache:
    """Minimal arena matching Qwen4DeviceCache / Qwen4PackedCache layout for CPU Triton interpreter."""

    def __init__(self, rows: int, pages_per_row: int, *, dtype: torch.dtype, is_packed: bool = False, token_rows=None):
        page = 128
        full_layers = 4
        kv_heads = 2
        head_dim = 16
        idx_dim = 8
        unit_elems = 2 * page * kv_heads * head_dim  # 8192
        index_units = 1  # 4 * 128 * 8 = 4096 <= 8192
        block_units = full_layers + index_units  # 5
        mtp_block_elems = unit_elems + page * idx_dim  # 9216
        # Pick slab_units so slab_elems is divisible by mtp_block_elems and block_units * unit_elems
        # LCM(5 * 8192, 9216) = LCM(40960, 9216) = 368640 -> 45 units = 9 target blocks = 40 mtp blocks
        slab_units = 45
        mtp_bps = (slab_units * unit_elems) // mtp_block_elems  # 40
        slabs = 3
        self.geometry = _Geom(
            full_layers=full_layers,
            index_units=index_units,
            kv_heads=kv_heads,
            head_dim=head_dim,
            index_dim=idx_dim,
            slab_units=slab_units,
            block_units=block_units,
            unit_elements=unit_elems,
            mtp_blocks_per_slab=mtp_bps,
            mtp_block_elements=mtp_block_elems,
        )
        self.storage = torch.full((slabs * slab_units * unit_elems,), -99.0, dtype=dtype, device=DEVICE)
        page_elems = page * kv_heads * head_dim
        self.keys = torch.as_strided(
            self.storage, (slabs * slab_units, page, kv_heads, head_dim), (unit_elems, kv_heads * head_dim, head_dim, 1)
        )
        self.values = torch.as_strided(
            self.storage,
            (slabs * slab_units, page, kv_heads, head_dim),
            (unit_elems, kv_heads * head_dim, head_dim, 1),
            storage_offset=page_elems,
        )
        self.index_rows = self.storage.view(-1, idx_dim)
        self.mtp_keys = torch.as_strided(
            self.storage,
            (slabs * mtp_bps, page, kv_heads, head_dim),
            (mtp_block_elems, kv_heads * head_dim, head_dim, 1),
        )
        self.mtp_values = torch.as_strided(
            self.storage,
            (slabs * mtp_bps, page, kv_heads, head_dim),
            (mtp_block_elems, kv_heads * head_dim, head_dim, 1),
            storage_offset=page_elems,
        )
        # Distinct non-null slabs/slots per row and page (slab 0 slot 0 reserved as null page).
        slab_ids = torch.zeros((rows, pages_per_row), dtype=torch.int32, device=DEVICE)
        slotnums = torch.zeros((rows, pages_per_row), dtype=torch.int32, device=DEVICE)
        for r in range(rows):
            for p in range(pages_per_row):
                slab_ids[r, p] = 1 + ((r + p) % 2)
                slotnums[r, p] = 1 + ((r * pages_per_row + p) % 7)
        grp0 = _Group(slab_ids, slotnums, torch.zeros(rows, dtype=torch.int32, device=DEVICE), False)
        grp2 = _Group(slab_ids.clone(), slotnums.clone(), torch.zeros(rows, dtype=torch.int32, device=DEVICE), False)
        self.groups = (grp0, _Group(slab_ids, slotnums, torch.zeros(rows, dtype=torch.int32, device=DEVICE), True), grp2)
        if is_packed:
            self.token_rows = token_rows

    def kv_tensors(self, group: int = 0):
        return (self.keys, self.values) if group == 0 else (self.mtp_keys, self.mtp_values)

    def locations(self, group_index: int, positions: torch.Tensor, *, block_tokens: int = 128):
        grp = self.groups[group_index]
        width = grp.slab_ids.shape[1]
        if hasattr(self, "token_rows"):
            flat = positions.reshape(-1)
            cols = flat.div(block_tokens, rounding_mode="floor") - grp.first_blocks[self.token_rows]
            offs = flat.remainder(block_tokens)
            gather = cols.clamp(0, width - 1).long()
            slabs = grp.slab_ids[self.token_rows, gather]
            slots = grp.slotnums[self.token_rows, gather]
            valid = (cols >= 0) & (cols < width) & (flat >= 0)
            return (
                torch.where(valid, slabs, 0).view_as(positions),
                torch.where(valid, slots, 0).view_as(positions),
                torch.where(valid, offs, 0).view_as(positions),
            )
        logical = positions.div(block_tokens, rounding_mode="floor")
        first = grp.first_blocks.view((-1,) + (1,) * (positions.ndim - 1))
        cols = logical - first
        gather = cols.flatten(1).clamp(0, width - 1).long()
        slabs = torch.gather(grp.slab_ids, 1, gather).view_as(cols)
        slots = torch.gather(grp.slotnums, 1, gather).view_as(cols)
        valid = (cols >= 0) & (cols < width) & (positions >= 0)
        offs = positions.remainder(block_tokens)
        return torch.where(valid, slabs, 0), torch.where(valid, slots, 0), torch.where(valid, offs, 0)

    def kv_page_locations(self, group: int, layer: int, positions: torch.Tensor):
        slabs, slots, offs = self.locations(group, positions)
        if group == 0:
            pages = slabs * self.geometry.slab_units + slots * self.geometry.block_units + layer
        else:
            pages = slabs * self.geometry.mtp_blocks_per_slab + slots
        return pages.long(), offs.long()

    def index_key_rows(self, layer: int, positions: torch.Tensor, *, group: int = 0):
        g = self.geometry
        rpu = g.unit_elements // g.index_dim
        if group == 0:
            pages, offs = self.kv_page_locations(0, g.full_layers, positions)
            return pages * rpu + layer * 128 + offs
        pages, offs = self.kv_page_locations(2, layer, positions)
        mtp_rpb = g.mtp_block_elements // g.index_dim
        return pages * mtp_rpb + rpu + offs


def _ref_norm_rope(x: torch.Tensor, w: torch.Tensor, eps: float, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    normed = _bf(xf * inv * (1.0 + w.float()))
    r = cos.shape[-1]
    head, rest = normed[..., :r], normed[..., r:]
    h1, h2 = head.chunk(2, dim=-1)
    rot_half = torch.cat((-h2, h1), dim=-1)
    turned = _bf(_bf(head * cos.float()) + _bf(rot_half * sin.float()))
    return torch.cat((turned, rest), dim=-1)


def test_fused_qsa_kv_store_target_mtp_packed_and_invalid():
    norms = _load("norms")
    HEADS, KV_HEADS, DIM, IDX_HEADS, IDX_DIM, ROTARY = 4, 2, 16, 2, 8, 4
    WIDTH = HEADS * 2 * DIM + 2 * KV_HEADS * DIM + (IDX_HEADS + 1) * IDX_DIM
    EPS = 1e-6
    dtype = torch.float32 if INTERPRET else torch.bfloat16

    for B, T, cg, layer, shift, packed, pos_vals in (
        (2, 1, 0, 3, 0, False, [[127], [128]]),        # TARGET_GROUP across page boundary
        (2, 1, 2, 0, 1, False, [[127], [0]]),          # MTP_GROUP shift=1 crosses 127->128 page boundary!
        (1, 4, 0, 2, 0, True, [[5, 6, 130, 131]]),     # Packed multi-row prefill
        (2, 1, 0, 1, 0, False, [[-1], [10]]),          # Out-of-lease negative position -> null page
    ):
        torch.manual_seed(10 + B + T + cg + layer + shift)
        rows = 2 if packed else B
        token_rows = torch.tensor([0, 0, 1, 1], dtype=torch.long, device=DEVICE) if packed else None
        cache_ref = _FakeQsaCache(rows, 3, dtype=dtype, is_packed=packed, token_rows=token_rows)
        cache_new = _FakeQsaCache(rows, 3, dtype=dtype, is_packed=packed, token_rows=token_rows)

        # Keep inputs representable in BF16 so FP32-interpreter and BF16-CUDA follow identical rounding.
        fused_out = _bf(torch.randn(B, T, WIDTH) * 0.5).to(DEVICE, dtype)
        qw = _bf(torch.randn(DIM) * 0.1).to(DEVICE, dtype)
        kw = _bf(torch.randn(DIM) * 0.1).to(DEVICE, dtype)
        iqw = _bf(torch.randn(IDX_DIM) * 0.1).to(DEVICE, dtype)
        ang = torch.randn(B, T, ROTARY)
        cos = _bf(ang.cos()).to(DEVICE, dtype)
        sin = _bf(ang.sin()).to(DEVICE, dtype)
        positions = torch.tensor(pos_vals, dtype=torch.long, device=DEVICE)

        q_end = HEADS * 2 * DIM
        k_end = q_end + KV_HEADS * DIM
        v_end = k_end + KV_HEADS * DIM
        iq_end = v_end + IDX_HEADS * IDX_DIM
        q_in, _ = fused_out[..., :q_end].view(B, T, HEADS, 2 * DIM).chunk(2, dim=-1)
        k_in = fused_out[..., q_end:k_end].view(B, T, KV_HEADS, DIM)
        v_in = fused_out[..., k_end:v_end].view(B, T, KV_HEADS, DIM)
        iq_in = fused_out[..., v_end:iq_end].view(B, T, IDX_HEADS, IDX_DIM)
        ik_in = fused_out[..., iq_end:]

        q_ref = _ref_norm_rope(q_in, qw, EPS, cos[:, :, None], sin[:, :, None]).to(dtype)
        k_ref = _ref_norm_rope(k_in, kw, EPS, cos[:, :, None], sin[:, :, None]).to(dtype)
        iq_ref = _ref_norm_rope(iq_in, iqw, EPS, cos[:, :, None], sin[:, :, None]).to(dtype)
        phys = positions + shift if shift else positions
        pg, off = cache_ref.kv_page_locations(cg, layer, phys)
        kc_r, vc_r = cache_ref.kv_tensors(cg)
        kc_r[pg, off] = k_ref
        vc_r[pg, off] = v_in
        idx_loc = cache_ref.index_key_rows(layer, phys, group=cg)
        cache_ref.index_rows[idx_loc] = ik_in

        q_new, iq_new = norms.fused_qkv_idx_norm_rope_kv_store(
            fused_out, qw, kw, iqw, EPS, cos, sin, positions, cache_new,
            cache_group=cg, cache_layer=layer, storage_shift=shift,
            heads=HEADS, kv_heads=KV_HEADS, head_dim=DIM, idx_heads=IDX_HEADS, idx_dim=IDX_DIM,
            pdl=False, interpreted=INTERPRET,
        )
        torch.testing.assert_close(q_new.float(), q_ref.float(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(iq_new.float(), iq_ref.float(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cache_new.storage.float(), cache_ref.storage.float(), atol=1e-5, rtol=1e-5)

    # Empty page table must fail loudly rather than indexing column -1.
    empty_cache = _FakeQsaCache(1, 1, dtype=dtype)
    empty_cache.groups[0].slab_ids = empty_cache.groups[0].slab_ids[:, :0]
    fused_1 = torch.zeros((1, 1, WIDTH), dtype=dtype, device=DEVICE)
    with pytest.raises(ValueError, match="page table width"):
        norms.fused_qkv_idx_norm_rope_kv_store(
            fused_1,
            torch.zeros(DIM, dtype=dtype, device=DEVICE),
            torch.zeros(DIM, dtype=dtype, device=DEVICE),
            torch.zeros(IDX_DIM, dtype=dtype, device=DEVICE),
            EPS,
            torch.ones((1, 1, ROTARY), dtype=dtype, device=DEVICE),
            torch.zeros((1, 1, ROTARY), dtype=dtype, device=DEVICE),
            torch.zeros((1, 1), dtype=torch.long, device=DEVICE),
            empty_cache,
            cache_group=0, cache_layer=0, storage_shift=0,
            heads=HEADS, kv_heads=KV_HEADS, head_dim=DIM, idx_heads=IDX_HEADS, idx_dim=IDX_DIM,
            pdl=False, interpreted=INTERPRET,
        )


def test_hc_b1_down_projection_shared_counters():
    hyper = _load("hyper")
    dtype = torch.float32 if INTERPRET else torch.bfloat16
    torch.manual_seed(3)
    width, outputs = 128, 20  # 128 / 16 = 8 (power of two); 20 is non-multiple of BLOCK_N=8
    normed = _bf(torch.randn(1, width) * 0.5).to(DEVICE, dtype)
    proj = _bf(torch.randn(outputs, width) * (width**-0.5)).to(DEVICE, dtype)
    want = _bf(F.linear(normed.float(), proj.float()))
    counters = hyper.counters_for(DEVICE)
    for _ in range(2):
        got = hyper.down_projection(normed, proj, counters, pdl=False, interpreted=INTERPRET)
        assert int(counters.abs().sum()) == 0, "HC _down_b1_kernel leaked shared counters"
        torch.testing.assert_close(got.float(), want, atol=1e-2, rtol=1e-2)


def test_ple_decode_ngram_and_fused_inplace_cross_slot_and_eos():
    ple = _load("ple")
    hyper = _load("hyper")
    indexing = _load("indexing")
    dtype = torch.float32 if INTERPRET else torch.bfloat16

    B, HIDDEN, STREAMS = 3, 16, 4
    WIDTH = HIDDEN * STREAMS
    HEADS_PER, HEADS, HEAD_DIM = 4, 8, 8
    EOS = 248044
    EPS = 1e-6
    SLOTS = 6
    TABLE_ROWS = 256
    ROWS_PER_SCALE = 16

    torch.manual_seed(42)
    table = _bf(torch.randn(TABLE_ROWS, HEAD_DIM) * 0.5).to(DEVICE, dtype)
    row_scales = (torch.rand(TABLE_ROWS // ROWS_PER_SCALE) * 0.5 + 0.5).to(DEVICE, torch.float32)
    multipliers = torch.tensor([1111111, 2222223, 3333337], dtype=torch.long, device=DEVICE)
    head_sizes = torch.full((HEADS,), TABLE_ROWS // HEADS, dtype=torch.long, device=DEVICE)
    head_offsets = torch.arange(HEADS, dtype=torch.long, device=DEVICE) * (TABLE_ROWS // HEADS)

    key_w = _bf(torch.randn(WIDTH, HEADS * HEAD_DIM) * 0.2).to(DEVICE, dtype)
    val_w = _bf(torch.randn(HIDDEN, HEADS * HEAD_DIM) * 0.2).to(DEVICE, dtype)
    kv_w = torch.cat((key_w, val_w), dim=0).contiguous()
    nk_w = _bf(torch.randn(WIDTH) * 0.1).to(DEVICE, dtype)
    nq_w = _bf(torch.randn(WIDTH) * 0.1).to(DEVICE, dtype)
    nc_w = _bf(torch.randn(WIDTH) * 0.1).to(DEVICE, dtype)
    conv_w = _bf(torch.randn(WIDTH, 1, 4) * 0.2).to(DEVICE, dtype)

    init_ctx = torch.randint(0, 50000, (SLOTS, 2, 2), dtype=torch.long, device=DEVICE)
    init_ctx[0, 0, 1] = EOS  # row 0 hits EOS boundary (second token clamped to EOS)
    init_conv = _bf(torch.randn(SLOTS, 2, 1, WIDTH, 9) * 0.3).to(DEVICE, dtype)
    # Row 0 crosses state slot (0,0)->(4,1); rows 1 and 2 update in-place (read == write).
    r_slabs = torch.tensor([0, 1, 2], dtype=torch.long, device=DEVICE)
    r_slots = torch.tensor([0, 0, 1], dtype=torch.long, device=DEVICE)
    w_slabs = torch.tensor([4, 1, 2], dtype=torch.long, device=DEVICE)
    w_slots = torch.tensor([1, 0, 1], dtype=torch.long, device=DEVICE)
    tok_ids = torch.tensor([[101], [202], [303]], dtype=torch.long, device=DEVICE)
    h_in = _bf(torch.randn(B, WIDTH) * 0.5).to(DEVICE, dtype)
    blk_in = _bf(torch.randn(B, HIDDEN) * 0.5).to(DEVICE, dtype)
    log_in = _bf(torch.randn(B, STREAMS) * 0.5).to(DEVICE, dtype)

    def group_rmsnorm(x, w):
        g = x.float().unflatten(-1, (STREAMS, HIDDEN))
        n = g * torch.rsqrt(g.square().mean(-1, keepdim=True) + EPS)
        return _bf(n.flatten(-2) * (1.0 + w.float())).to(dtype)

    table_ptr = 0 if INTERPRET else int(table.data_ptr())
    for pending in (None, (blk_in, log_in)):
        ctx_ref = init_ctx.clone()
        cv_ref = init_conv.clone()
        h_r = hyper.apply_pending(h_in.bfloat16(), (blk_in.bfloat16(), log_in.bfloat16()), STREAMS).to(dtype) if pending is not None else h_in
        context = ctx_ref[r_slabs, r_slots]
        conv_state = cv_ref[r_slabs, r_slots][:, 0]
        cur, prev, sec = indexing.ngram_token_shifts(tok_ids, context, EOS)
        m0, m1, m2 = multipliers.tolist()
        emb_parts = []
        for head in range(HEADS):
            mixed = (cur * m0) ^ (prev * m1)
            if head >= HEADS_PER:
                mixed = mixed ^ (sec * m2)
            row_id = torch.remainder(mixed, int(head_sizes[head])) + int(head_offsets[head])
            vals = table[row_id].float() * row_scales[row_id // ROWS_PER_SCALE].unsqueeze(-1)
            emb_parts.append(_bf(vals))
        emb_ref = torch.cat(emb_parts, dim=-1).to(dtype)
        hist_ref = torch.cat((context, tok_ids), dim=1)[:, -2:]
        kv_ref = _bf(F.linear(emb_ref.float(), kv_w.float())).to(dtype)
        key_r = group_rmsnorm(kv_ref[..., :WIDTH], nk_w).unflatten(-1, (STREAMS, HIDDEN))
        val_r = kv_ref[..., WIDTH:]
        qry_r = group_rmsnorm(h_r[:, None], nq_w).unflatten(-1, (STREAMS, HIDDEN))
        gate_r = _bf(_bf(key_r.float() * qry_r.float()).sum(-1, keepdim=True)) / math.sqrt(HIDDEN)
        gate_r = _bf(gate_r)
        gate_r = _bf(_bf(gate_r.abs().clamp_min(1e-6).sqrt()) * gate_r.sign())
        gated_r = _bf(_bf(torch.sigmoid(gate_r)) * val_r.unsqueeze(-2).float()).to(dtype)
        gn_r = group_rmsnorm(gated_r.flatten(-2), nc_w)
        win_r = torch.cat((conv_state, gn_r.transpose(1, 2)), dim=-1)
        conv_r = _bf(F.silu(_bf(F.conv1d(win_r.float(), conv_w.float(), groups=WIDTH, dilation=3)))).transpose(1, 2)
        added_r = _bf(gated_r.flatten(-2).float() + conv_r.float())
        h_ref = _bf(h_r.float() + added_r[:, 0])
        ctx_ref[w_slabs, w_slots] = hist_ref
        cv_ref[w_slabs, w_slots] = win_r[..., -9:][:, None]

        ctx_got = init_ctx.clone()
        cv_got = init_conv.clone()
        toks1d = tok_ids[:, 0].contiguous()
        emb_got = ple.ple_decode_ngram_lookup(
            toks1d, ctx_got, r_slabs, r_slots, eos=EOS,
            table=table, table_device_ptr=table_ptr,
            row_scales=row_scales, rows_per_scale=ROWS_PER_SCALE,
            multipliers=multipliers, head_sizes=head_sizes, head_offsets=head_offsets,
            heads_per_ngram=HEADS_PER, pdl=False, interpreted=INTERPRET,
        )
        kv_got = _bf(F.linear(emb_got.float(), kv_w.float())).to(dtype)
        h_got = ple.ple_decode_fused(
            h_in, pending, kv_got, nk_w, nq_w, nc_w, conv_w,
            cv_got, r_slabs, r_slots, w_slabs, w_slots,
            eps=EPS, streams=STREAMS, token_ids=toks1d, ngram_context=ctx_got,
            pdl=False, interpreted=INTERPRET,
        )
        torch.testing.assert_close(emb_got.float(), emb_ref[:, 0].float(), atol=1e-5, rtol=1e-5)
        assert torch.equal(ctx_got, ctx_ref)
        torch.testing.assert_close(h_got.float(), h_ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(cv_got.float(), cv_ref.float(), atol=2e-2, rtol=2e-2)
        # Untouched slot (slot 3, and row 0's source slot (0,0) which crossed to (4,1)) must be bit-exact.
        assert torch.equal(ctx_got[0, 0], init_ctx[0, 0])
        assert torch.equal(cv_got[0, 0], init_conv[0, 0])
        assert torch.equal(ctx_got[3], init_ctx[3])
        assert torch.equal(cv_got[3], init_conv[3])


def test_qsa_scores_persistent_fill_invalid_align_stride_and_radix_dispatch(monkeypatch):
    scores_ops = _load("qsa_scores")
    dtype = torch.float32 if INTERPRET else torch.bfloat16
    PAGE, BLOCK, EPS = 128, 4, 1e-6
    ROWS, HEADS, DIM, ROTARY = 8, 2, 16, 8
    # ROWS=8 -> max_tiles=max(32, 256//8)=32 (512 blocks). NUM_BLOCKS=545 forces:
    # (1) persistent grid-stride loop (total_tiles=35 > grid_tiles=32 -> 2 iterations), and
    # (2) align_stride=4 padding (545 -> row stride 548, divisible by 4 for float4 radix top-k).
    NUM_BLOCKS = 545
    TOP = 16
    LAYERS = 4
    ROWS_PER_UNIT = LAYERS * PAGE

    for shift in (0, 1):
        torch.manual_seed(60 + shift)
        pages = -(-(NUM_BLOCKS * BLOCK + shift) // PAGE)
        arena_pages = 24
        table = torch.randint(0, arena_pages, (ROWS, pages), dtype=torch.long, device=DEVICE)
        page_rows = (table * ROWS_PER_UNIT).contiguous()
        index_rows = _bf(torch.randn(arena_pages * ROWS_PER_UNIT, DIM) * 0.5).to(DEVICE, dtype)
        queries = _bf(torch.randn(ROWS, HEADS, DIM) * 0.5).to(DEVICE, dtype)
        weight = _bf(torch.randn(DIM) * 0.1).to(DEVICE, dtype)
        ang = torch.randn(NUM_BLOCKS, ROTARY)
        cos = _bf(ang.cos()).to(DEVICE, dtype)
        sin = _bf(ang.sin()).to(DEVICE, dtype)
        positions = torch.tensor(
            [2, 15, 63, 511, 2047, 2051, NUM_BLOCKS * BLOCK - 5, NUM_BLOCKS * BLOCK - 1],
            dtype=torch.long,
            device=DEVICE,
        )

        got = scores_ops.block_scores(
            index_rows, page_rows, 2, queries, positions, weight, EPS, cos, sin, BLOCK,
            shift=shift, fill_invalid=False, pdl=False, align_stride=4, interpreted=INTERPRET,
        )
        assert got.shape == (ROWS, NUM_BLOCKS)
        assert got.stride(0) == 548 and got.stride(0) % 4 == 0
        want = scores_ops.block_scores_reference(
            index_rows.bfloat16(), page_rows, 2, queries.bfloat16(), positions, weight.bfloat16(),
            EPS, cos.bfloat16(), sin.bfloat16(), BLOCK, shift=shift,
        )
        for r in range(ROWS):
            comp = int(positions[r] + 1) // BLOCK
            if comp > 0:
                torch.testing.assert_close(got[r, :comp], want[r, :comp], atol=2e-2, rtol=2e-2)

    # Empty rows / empty blocks return empty scores without launching a zero grid.
    empty_scores = scores_ops.block_scores(
        index_rows, page_rows[:0], 0, queries[:0], positions[:0], weight, EPS, cos, sin, BLOCK,
        fill_invalid=False, align_stride=4, interpreted=INTERPRET,
    )
    assert empty_scores.shape == (0, NUM_BLOCKS)

    # Verify select_from_scores return_counts=False/True behavior and radix dispatch condition.
    sel_with, cnt_with = scores_ops.select_from_scores(want, positions, BLOCK, TOP, return_counts=True)
    sel_no, cnt_no = scores_ops.select_from_scores(want, positions, BLOCK, TOP, return_counts=False)
    assert cnt_no is None
    assert torch.equal(sel_with, sel_no)
    assert cnt_with.tolist() == [0, 4, 16, 16, 16, 16, 16, 16]
    if not INTERPRET:
        # On CUDA, verify select_from_scores dispatches to qsa_topk_radix_sorted and matches sorted top-k.
        sel_rad, cnt_rad = scores_ops.select_from_scores(got, positions, BLOCK, TOP, pdl=True, return_counts=True)
        assert sel_rad.dtype == torch.int32
        assert torch.equal(cnt_rad, cnt_with)
        for r in range(ROWS):
            c = int(cnt_rad[r])
            if c > 0:
                g_list = sel_rad[r, :c].tolist()
                assert g_list == sorted(g_list)
                assert set(g_list) == set(sel_with[r, :c].tolist())
    else:
        # On CPU, verify the CUDA radix dispatch gate calls _get_topk_radix_sorted when CUDA/aligned.
        called = {}

        def _fake_radix(sc, pos, blk, top, *, pdl=False):
            called["args"] = (sc.shape, sc.stride(0), blk, top, pdl)
            return torch.zeros((sc.shape[0], top), dtype=torch.int32)

        class _CudaLike(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        monkeypatch.setattr(scores_ops, "_get_topk_radix_sorted", lambda: _fake_radix)
        sc_fake = got.as_subclass(_CudaLike)
        pos_fake = positions.as_subclass(_CudaLike)
        out_sel, out_cnt = scores_ops.select_from_scores(sc_fake, pos_fake, BLOCK, TOP, pdl=True, return_counts=False)
        assert out_cnt is None
        assert out_sel.dtype == torch.int32
        assert called["args"] == ((ROWS, NUM_BLOCKS), 548, BLOCK, TOP, True)

