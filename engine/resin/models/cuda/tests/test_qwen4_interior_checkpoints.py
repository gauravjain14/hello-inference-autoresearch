"""Direct CPU unit tests for Qwen4 interior checkpoints, cache geometry, and varlen GDN.

Exercises the real production implementations of:
* ``Qwen4GatedDeltaNet.forward`` (single-row and multi-row ``interior_checkpoints``);
* ``Qwen4PLELayer.forward`` (single-row and multi-row ``interior_checkpoints``);
* ``Qwen4CacheGeometry`` and ``state_block_tokens()`` (including ``private_boundary_block``);
* ``gdn_varlen_recurrent`` / ``gdn_varlen_recurrent_reference`` (varlen GQA recurrence).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_MODELS = Path(__file__).resolve().parents[1]
_QWEN4 = _MODELS / "resin_models_cuda" / "qwen4"


def _module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


def _load_qwen4_module(name: str):
    path = _QWEN4 / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"resin_models_cuda.qwen4.{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def qwen4_modules(monkeypatch):
    """Load real ``config``, ``packing``, ``indexing``, ``gdn_prefill``, ``cache``, and ``model``."""
    # Ensure lightweight package stubs exist for CPU-only execution without GPU-only kernels.
    pkg_root = _module("resin_models_cuda", __path__=[str(_MODELS / "resin_models_cuda")])
    pkg_q4 = _module("resin_models_cuda.qwen4", __path__=[str(_QWEN4)])
    pkg_q35 = _module("resin_models_cuda.qwen3_5", __path__=[])
    monkeypatch.setitem(sys.modules, "resin_models_cuda", pkg_root)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen4", pkg_q4)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen3_5", pkg_q35)
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen3_5.cache",
        _module("resin_models_cuda.qwen3_5.cache", DeviceCache=type("_DeviceCache", (), {})),
    )

    # Stub GPU-only kernel modules that model.py imports at top level.
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen4.attention",
        _module(
            "a",
            apply_partial_rotary=None,
            rms_norm_one_centered=lambda x, w, eps: (
                x.float()
                * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
                * (1.0 + w.float())
            ).to(x.dtype),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen4.hyper",
        _module(
            "h",
            apply_pending=None,
            counters_for=None,
            hyper_decode=None,
            pad_projection=None,
            prefill_mode=lambda: "torch",
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen4.moe_decode",
        _module(
            "md",
            MAX_DECODE_ROWS=16,
            TOPK=8,
            block_operands=None,
            counters_for=None,
            decode_mode=lambda: "eager",
            moe_decode=None,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen4.moe",
        _module("mf", fused_experts_fp8=None),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen4.norms",
        _module("n", gated_rms_norm=None, rms_norm_one_centered=None),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen4.pdl",
        _module("p", decode_pdl=lambda: False),
    )

    # Stub resin CacheLayout / CacheGroupLayout for cache.py CPU checks without native extension.
    class _CacheGroupFamily:
        STATE = "STATE"

    class _CacheGroupLayout:
        def __init__(
            self,
            block_tokens,
            *,
            blocks_per_slab=1,
            family=None,
            private_boundary_block=False,
        ):
            self.block_tokens = block_tokens
            self.blocks_per_slab = blocks_per_slab
            self.family = family
            self.private_boundary_block = private_boundary_block

    class _CacheLayout:
        def __init__(self, *, parent_capacity, groups, decode_write_extra_tokens=0):
            self.parent_capacity = parent_capacity
            self.groups = list(groups)
            self.decode_write_extra_tokens = decode_write_extra_tokens

    monkeypatch.setitem(
        sys.modules,
        "resin",
        _module(
            "resin",
            CacheGroupFamily=_CacheGroupFamily,
            CacheGroupLayout=_CacheGroupLayout,
            CacheLayout=_CacheLayout,
        ),
    )
    monkeypatch.setitem(sys.modules, "resin.backend", _module("rb", __path__=[]))
    monkeypatch.setitem(
        sys.modules, "resin.backend.cache_storage", _module("rbc", layered_cache_buffers=None)
    )
    monkeypatch.setitem(sys.modules, "resin.backend.cuda", _module("rbcu", __path__=[]))
    monkeypatch.setitem(
        sys.modules,
        "resin.backend.cuda.slab",
        _module(
            "rbcs",
            DevicePageGroup=object,
            GraphPageTableArena=type("_Arena", (), {}),
            graph_scratch_address=None,
            graph_scratch_parent_count=lambda *a, **k: 0,
            stage_page_groups=None,
            state_view_factory=lambda *a, **k: None,
        ),
    )
    monkeypatch.setitem(sys.modules, "resin.backend.plans", _module("rbp", PagedCachePlan=object))
    monkeypatch.setitem(
        sys.modules, "resin.backend.resources", _module("rbr", CachePoolBinding=object)
    )

    config_mod = _load_qwen4_module("config")
    packing_mod = _load_qwen4_module("packing")
    indexing_mod = _load_qwen4_module("indexing")
    gdn_prefill_mod = _load_qwen4_module("gdn_prefill")

    # Wire FLA's chunk_gated_delta_rule to the exact CPU reference for CPU model tests.
    def _cpu_chunk_gdn(
        q, k, v, *, g, beta, initial_state, output_final_state=True, use_qk_l2norm_in_kernel=True, cu_seqlens
    ):
        assert output_final_state and use_qk_l2norm_in_kernel
        return gdn_prefill_mod.gdn_varlen_recurrent_reference(
            q, k, v, g, beta, initial_state, cu_seqlens
        )

    monkeypatch.setitem(sys.modules, "fla", _module("fla", __path__=[]))
    monkeypatch.setitem(sys.modules, "fla.ops", _module("fla.ops", __path__=[]))
    monkeypatch.setitem(
        sys.modules,
        "fla.ops.gated_delta_rule",
        _module("fla.ops.gated_delta_rule", chunk_gated_delta_rule=_cpu_chunk_gdn),
    )

    cache_mod = _load_qwen4_module("cache")
    model_mod = _load_qwen4_module("model")
    return SimpleNamespace(
        config=config_mod,
        packing=packing_mod,
        indexing=indexing_mod,
        gdn_prefill=gdn_prefill_mod,
        cache=cache_mod,
        model=model_mod,
    )


def _tiny_config(config_mod):
    return config_mod.Qwen4Config(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=4,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rotary_dim=4,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        norm_topk_prob=True,
        hc_count=2,
        hc_lowrank=4,
        ple_layer_ids=(0,),
        ple_embed_dim=16,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=8,
        seed=1,
        indexer_n_heads=2,
        indexer_head_dim=8,
        indexer_budget=64,
        indexer_compress_ratio=4,
        eos_token_id=63,
    )


@pytest.mark.parametrize(
    ("lengths", "entries"),
    [
        ((9,), [(0, 4, 2, 0)]),  # contiguous_single=True
        ((9, 5, 11), [(0, 4, 2, 0), (2, 7, 3, 0)]),  # multi-row with split & unsplit rows
    ],
)
@torch.no_grad()
def test_real_gdn_forward_interior_checkpoints_match_prefix_and_full_forward(
    qwen4_modules, lengths, entries
):
    torch.manual_seed(7)
    cfg = _tiny_config(qwen4_modules.config)
    gdn = qwen4_modules.model.Qwen4GatedDeltaNet(cfg)
    gdn.eval()

    rows, start = [], 0
    for length in lengths:
        rows.append((start, start + length))
        start += length
    packed = qwen4_modules.packing.PackedRows(rows, "cpu")
    interior = qwen4_modules.packing.InteriorCheckpoints(packed, entries)

    hidden = torch.randn(1, packed.tokens, cfg.hidden_size)
    init_rec = torch.randn(
        len(rows),
        cfg.linear_num_value_heads,
        cfg.linear_key_head_dim,
        cfg.linear_value_head_dim,
    )
    init_conv = torch.randn(len(rows), cfg.linear_conv_dim, cfg.linear_conv_kernel_dim - 1)
    fake_cache = SimpleNamespace(
        recurrent_states=torch.zeros(
            5, 1, 2, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
        ),
        convolution_states=torch.zeros(5, 1, 2, cfg.linear_conv_dim, cfg.linear_conv_kernel_dim - 1),
    )

    out_ref, rec_ref, conv_ref = gdn(hidden, init_rec.clone(), init_conv.clone(), packing=packed)
    out_got, rec_got, conv_got = gdn(
        hidden,
        init_rec.clone(),
        init_conv.clone(),
        packing=packed,
        interior_checkpoints=interior,
        cache=fake_cache,
        linear_layer=1,
    )

    torch.testing.assert_close(out_got, out_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(rec_got, rec_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(conv_got, conv_ref, rtol=0, atol=0)

    # Each checkpoint written to fake_cache must equal the final state of a prefix-only forward.
    for row, offset, slab, slot in entries:
        row_start = rows[row][0]
        prefix_pack = qwen4_modules.packing.PackedRows([(0, offset)], "cpu")
        _, prefix_rec, prefix_conv = gdn(
            hidden[:, row_start : row_start + offset],
            init_rec[row : row + 1].clone(),
            init_conv[row : row + 1].clone(),
            packing=prefix_pack,
        )
        torch.testing.assert_close(
            fake_cache.recurrent_states[slab, slot, 1], prefix_rec[0], rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            fake_cache.convolution_states[slab, slot, 1], prefix_conv[0], rtol=1e-5, atol=1e-5
        )


@pytest.mark.parametrize(
    ("lengths", "entries"),
    [
        ((12,), [(0, 6, 1, 0)]),
        ((12, 4, 15), [(0, 5, 1, 0), (2, 10, 2, 0)]),
    ],
)
@torch.no_grad()
def test_real_ple_forward_interior_checkpoints_match_prefix_and_full_forward(
    qwen4_modules, lengths, entries
):
    torch.manual_seed(11)
    cfg = _tiny_config(qwen4_modules.config)
    ple = qwen4_modules.model.Qwen4PLELayer(cfg, ple_index=0).to(torch.bfloat16)
    ple.ple_embedding.table = torch.randn(
        ple.ple_embedding.padded_rows, ple.ple_embedding.head_dim, dtype=torch.bfloat16
    )
    ple.eval()

    rows, start = [], 0
    for length in lengths:
        rows.append((start, start + length))
        start += length
    packed = qwen4_modules.packing.PackedRows(rows, "cpu")
    interior = qwen4_modules.packing.InteriorCheckpoints(packed, entries)

    hyper = torch.randn(1, packed.tokens, cfg.hc_hidden_size, dtype=torch.bfloat16)
    token_ids = torch.randint(0, cfg.vocab_size, (1, packed.tokens), dtype=torch.long)
    context = torch.randint(0, cfg.vocab_size, (len(rows), cfg.ngram_size - 1), dtype=torch.long)
    conv_state = torch.randn(
        len(rows), cfg.hc_hidden_size, cfg.ple_conv_state_length, dtype=torch.bfloat16
    )
    fake_cache = SimpleNamespace(
        ngram_context=torch.full((4, 1, cfg.ngram_size - 1), -1, dtype=torch.long),
        ple_conv_states=torch.zeros(
            4, 1, 1, cfg.hc_hidden_size, cfg.ple_conv_state_length, dtype=torch.bfloat16
        ),
    )

    out_ref, hist_ref, conv_ref = ple(hyper, token_ids, context, conv_state, packing=packed)
    out_got, hist_got, conv_got = ple(
        hyper,
        token_ids,
        context,
        conv_state,
        packing=packed,
        interior_checkpoints=interior,
        cache=fake_cache,
    )

    torch.testing.assert_close(out_got, out_ref, rtol=0, atol=0)
    assert torch.equal(hist_got, hist_ref)
    torch.testing.assert_close(conv_got, conv_ref, rtol=0, atol=0)

    for row, offset, slab, slot in entries:
        row_start = rows[row][0]
        prefix_pack = qwen4_modules.packing.PackedRows([(0, offset)], "cpu")
        _, prefix_hist, prefix_conv = ple(
            hyper[:, row_start : row_start + offset],
            token_ids[:, row_start : row_start + offset],
            context[row : row + 1],
            conv_state[row : row + 1],
            packing=prefix_pack,
        )
        assert torch.equal(fake_cache.ngram_context[slab, slot], prefix_hist[0])
        torch.testing.assert_close(
            fake_cache.ple_conv_states[slab, slot, 0], prefix_conv[0], rtol=2e-2, atol=2e-2
        )


def test_cache_geometry_state_block_tokens_and_private_boundary_block(qwen4_modules, monkeypatch):
    cache_mod = qwen4_modules.cache
    cfg = _tiny_config(qwen4_modules.config)

    monkeypatch.delenv(cache_mod.STATE_BLOCK_TOKENS_ENV, raising=False)
    assert cache_mod.state_block_tokens() == cache_mod.STATE_BLOCK_TOKENS

    monkeypatch.setenv(cache_mod.STATE_BLOCK_TOKENS_ENV, "256")
    assert cache_mod.state_block_tokens() == 256

    for bad in ("0", "-128", "100", "not-an-int"):
        monkeypatch.setenv(cache_mod.STATE_BLOCK_TOKENS_ENV, bad)
        with pytest.raises(ValueError):
            cache_mod.state_block_tokens()

    geom_plain = cache_mod.Qwen4CacheGeometry.from_config(
        cfg, include_mtp=False, state_block_tokens=256
    )
    geom_mtp = cache_mod.Qwen4CacheGeometry.from_config(
        cfg, include_mtp=True, state_block_tokens=256
    )
    assert geom_mtp.full_layers == geom_plain.full_layers + 1
    assert geom_mtp.drafter_offset % 8 == 0
    assert geom_mtp.state_bytes == geom_mtp.drafter_offset + 8
    assert geom_mtp.block_bytes == geom_mtp.block_units * geom_mtp.unit_bytes

    layout_plain = geom_plain.layout(16)
    layout_mtp = geom_mtp.layout(16)
    assert layout_plain.groups[0].private_boundary_block is False
    assert layout_mtp.groups[0].private_boundary_block is True
    assert layout_mtp.groups[1].block_tokens == 256


@torch.no_grad()
def test_gdn_varlen_recurrent_reference_matches_split_continuity(qwen4_modules):
    torch.manual_seed(3)
    gdn_mod = qwen4_modules.gdn_prefill
    q = torch.randn(1, 13, 2, 4)
    k = torch.randn(1, 13, 2, 4)
    v = torch.randn(1, 13, 4, 4)
    g = -torch.rand(1, 13, 4)
    beta = torch.sigmoid(torch.randn(1, 13, 4))
    h0 = torch.randn(2, 4, 4, 4)
    cu = torch.tensor([0, 8, 13], dtype=torch.long)

    out_full, ht_full = gdn_mod.gdn_varlen_recurrent(q, k, v, g, beta, h0, cu)
    # Splitting row 0 at 5 must yield identical outputs and final state.
    o1, h_mid = gdn_mod.gdn_varlen_recurrent(
        q[:, :5], k[:, :5], v[:, :5], g[:, :5], beta[:, :5], h0[:1], torch.tensor([0, 5])
    )
    o2, h_end = gdn_mod.gdn_varlen_recurrent(
        q[:, 5:8], k[:, 5:8], v[:, 5:8], g[:, 5:8], beta[:, 5:8], h_mid, torch.tensor([0, 3])
    )
    torch.testing.assert_close(torch.cat((o1, o2), dim=1), out_full[:, :8], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(h_end[0], ht_full[0], rtol=1e-6, atol=1e-6)
    # Non-zero decay must change the final state relative to zero decay.
    _, ht_zero_decay = gdn_mod.gdn_varlen_recurrent(q, k, v, torch.zeros_like(g), beta, h0, cu)
    assert float((ht_full - ht_zero_decay).abs().max()) > 1e-2
