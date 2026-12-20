"""CPU checks of Qwen4's 3-group cache geometry and arena addressing (TARGET, STATE, MTP).

Verifies that enabling MTP adds ``MTP_GROUP = 2`` (1 KV unit packed directly with 128
raw QSA index keys per 128-token page, zero slab slack) with ``decode_write_extra_tokens = 1``
and widens ``target_hidden_states`` to ``hc * H``, while keeping target and MTP KV/index
addresses disjoint and exporting all three groups in ``cache_storage_buffers``.
"""

from __future__ import annotations

import enum
import importlib.util
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_MODELS = Path(__file__).resolve().parents[1]  # engine/resin/models/cuda
_QWEN4 = _MODELS / "resin_models_cuda" / "qwen4"
_QWEN35 = _MODELS / "resin_models_cuda" / "qwen3_5"
_RESIN = _MODELS.parents[1] / "resin"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _Family(enum.Enum):
    HISTORY = 0
    STATE = 1


class _Retention(enum.Enum):
    FULL = 0
    WINDOW = 1


@dataclass(frozen=True)
class _GroupLayout:
    block_tokens: int
    blocks_per_slab: int
    family: _Family = _Family.HISTORY
    retention: _Retention = _Retention.FULL
    window_resident_block_count: int | None = None


@dataclass(frozen=True)
class _CacheLayout:
    parent_capacity: int
    groups: list[_GroupLayout]
    decode_write_extra_tokens: int = 0


def _tiny_config(config_mod):
    return config_mod.Qwen4Config(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rotary_dim=16,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        norm_topk_prob=True,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=(1,),
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=256,
        make_ngram_vocab_size_divisible_by=128,
        seed=1234,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=16,
        indexer_compress_ratio=4,
        eos_token_id=0,
    )


@pytest.fixture
def cache_modules(monkeypatch):
    def _mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    def _pkg(name):
        return _mod(name, __path__=[])

    fakes = {
        "resin": _mod(
            "resin",
            CacheGroupFamily=_Family,
            CacheGroupLayout=_GroupLayout,
            CacheLayout=_CacheLayout,
            CacheRetention=_Retention,
            __path__=[],
        ),
        "resin.backend": _pkg("resin.backend"),
        "resin.backend.cuda": _pkg("resin.backend.cuda"),
        "resin.backend.plans": _mod("p", PagedCachePlan=object),
        "resin.backend.resources": _mod(
            "r", CachePoolBinding=lambda layout, resource="": SimpleNamespace(layout=layout)
        ),
        "resin.models": _pkg("resin.models"),
        "resin.models.qwen3_5": _pkg("resin.models.qwen3_5"),
        "resin.models.qwen3_5.config": _mod("c", Qwen35Config=object),
        "resin_models_cuda": _pkg("resin_models_cuda"),
        "resin_models_cuda.qwen3_5": _pkg("resin_models_cuda.qwen3_5"),
        "resin_models_cuda.qwen4": _pkg("resin_models_cuda.qwen4"),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    real = (
        ("resin.backend.cache_storage", _RESIN / "backend" / "cache_storage.py"),
        ("resin.backend.cuda.slab", _RESIN / "backend" / "cuda" / "slab.py"),
        ("resin_models_cuda.qwen3_5.cache", _QWEN35 / "cache.py"),
        ("resin_models_cuda.qwen4.config", _QWEN4 / "config.py"),
        ("resin_models_cuda.qwen4.packing", _QWEN4 / "packing.py"),
        ("resin_models_cuda.qwen4.cache", _QWEN4 / "cache.py"),
    )
    for name, _ in real:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    loaded = {name: _load(name, path) for name, path in real}
    return loaded["resin_models_cuda.qwen4.config"], loaded["resin_models_cuda.qwen4.cache"]


def test_geometry_adds_mtp_group_and_decode_extra_token(cache_modules):
    config_mod, cache_mod = cache_modules
    cfg = _tiny_config(config_mod)
    plain = cache_mod.Qwen4CacheGeometry.from_config(cfg, include_mtp=False)
    mtp = cache_mod.Qwen4CacheGeometry.from_config(cfg, include_mtp=True)

    assert plain.full_layers == cfg.full_layer_count
    assert mtp.full_layers == cfg.full_layer_count
    assert plain.mtp_block_elements == 0
    assert mtp.mtp_block_elements == mtp.unit_elements + cache_mod.PAGE_TOKENS * cfg.indexer_head_dim
    assert mtp.slab_bytes % mtp.mtp_block_bytes == 0
    assert mtp.mtp_blocks_per_slab == mtp.slab_bytes // mtp.mtp_block_bytes
    assert plain.hidden_size == cfg.hidden_size
    assert mtp.hidden_size == cfg.hc_hidden_size

    plain_layout = plain.layout(4)
    mtp_layout = mtp.layout(4)
    assert len(plain_layout.groups) == 2 and plain_layout.decode_write_extra_tokens == 0
    assert len(mtp_layout.groups) == 3 and mtp_layout.decode_write_extra_tokens == 1
    assert mtp_layout.groups[cache_mod.MTP_GROUP].block_tokens == cache_mod.PAGE_TOKENS
    assert mtp_layout.groups[cache_mod.MTP_GROUP].blocks_per_slab == mtp.mtp_blocks_per_slab


def test_mtp_group_kv_index_and_storage_buffers_are_disjoint(cache_modules):
    config_mod, cache_mod = cache_modules
    cfg = _tiny_config(config_mod)
    geom = cache_mod.Qwen4CacheGeometry.from_config(cfg, include_mtp=True)
    arena = cache_mod.Qwen4CacheArena("cpu", geom.layout(4), geom, max_batch_size=2)
    cache = arena.graph_cache(batch_size=1, sequence_capacity=256)
    # Assign distinct physical slabs to TARGET (slab 1), STATE (slab 2), MTP (slab 3).
    for group_idx, slab_id in enumerate((1, 2, 3)):
        cache.groups[group_idx].slab_ids.fill_(slab_id)
        cache.groups[group_idx].slotnums.copy_(
            torch.arange(cache.groups[group_idx].slotnums.shape[1], dtype=torch.int32)[None]
        )
        cache.groups[group_idx].first_blocks.zero_()

    positions = torch.tensor([[0, 1, 127, 128, 255]])
    t_pages, t_off = cache.kv_page_locations(cache_mod.TARGET_GROUP, 0, positions)
    m_pages, m_off = cache.kv_page_locations(cache_mod.MTP_GROUP, 0, positions)
    t_idx = cache.index_key_rows(0, positions, group=cache_mod.TARGET_GROUP)
    m_idx = cache.index_key_rows(0, positions, group=cache_mod.MTP_GROUP)

    assert set(t_idx.reshape(-1).tolist()).isdisjoint(set(m_idx.reshape(-1).tolist()))
    # Write distinct sentinels into MTP keys, MTP values, and MTP index keys; verify no overlap.
    mtp_keys, mtp_values = cache.kv_tensors(cache_mod.MTP_GROUP)
    assert mtp_keys.stride(0) == geom.mtp_block_elements
    assert mtp_values.stride(0) == geom.mtp_block_elements
    mtp_keys[m_pages, m_off] = 1.5
    mtp_values[m_pages, m_off] = 2.5
    cache.index_rows[m_idx] = 3.5
    assert torch.all(mtp_keys[m_pages, m_off] == 1.5)
    assert torch.all(mtp_values[m_pages, m_off] == 2.5)
    assert torch.all(cache.index_rows[m_idx] == 3.5)
    # Target slab 1 remained untouched.
    assert torch.all(cache.keys[t_pages, t_off] == 0)
    assert torch.all(cache.values[t_pages, t_off] == 0)
    assert torch.all(cache.index_rows[t_idx] == 0)
    # Both TARGET_GROUP and MTP_GROUP pages() work on the slots=True dataclass.
    expected_target_pages = (
        1 * geom.slab_units + torch.arange(2, dtype=torch.int32) * geom.block_units
    )[None]
    assert torch.equal(cache.pages(cache_mod.TARGET_GROUP, 0, geom.block_units), expected_target_pages)
    # mtp_view() exposes packed MTP KV and 1-layer page indices for FlashInfer.
    view = cache.mtp_view()
    assert view.keys.data_ptr() == mtp_keys.data_ptr()
    assert view.values.data_ptr() == mtp_values.data_ptr()
    expected_pages = (3 * geom.mtp_blocks_per_slab + torch.arange(2, dtype=torch.int32))[None]
    assert torch.equal(view.pages(cache_mod.MTP_GROUP, 0, 1), expected_pages)

    buffers = arena.cache_storage_buffers(
        ((0, [(1, 0)]), (1, [(2, 0)]), (2, [(3, 0)])),
        prefix_length=128,
    )
    assert len(buffers) == 3
    assert "target_hidden_states" in buffers[1]
    assert set(buffers[2]) == {"keys/0", "values/0", "index/0"}
    total_mtp_bytes = sum(tensor.numel() for tensor in buffers[2].values())
    assert total_mtp_bytes == geom.mtp_block_bytes


def test_state_group_4096_alignment_and_live_state_invariance(cache_modules):
    config_mod, cache_mod = cache_modules
    cfg = _tiny_config(config_mod)
    geom = cache_mod.Qwen4CacheGeometry.from_config(cfg, include_mtp=True)
    layout = geom.layout(8)

    assert cache_mod.STATE_BLOCK_TOKENS == 4096
    assert layout.groups[cache_mod.STATE_GROUP].block_tokens == 4096
    # Coupled (legacy default): lcm across all groups stays 4096.
    assert math.lcm(*(g.block_tokens for g in layout.groups), 256) == 4096
    # Decoupled prefix alignment (history groups only + state_tracking_interval=128) is 128,
    # while decode-phase checkpoint cadence retains STATE_BLOCK_TOKENS=4096.
    history_blocks = [g.block_tokens for g in layout.groups if g.family is not _Family.STATE]
    assert math.lcm(*history_blocks, 128) == 128
    assert math.lcm(128, layout.groups[cache_mod.STATE_GROUP].block_tokens) == 4096

    arena = cache_mod.Qwen4CacheArena("cpu", layout, geom, max_batch_size=2)
    cache = arena.graph_cache(batch_size=2, sequence_capacity=4096)
    state_group = cache.groups[cache_mod.STATE_GROUP]
    assert state_group.live_state is True
    assert state_group.slab_ids.shape == (2, 1)
    state_group.slab_ids.copy_(torch.tensor([[3], [5]], dtype=torch.int32))
    state_group.slotnums.copy_(torch.tensor([[0], [1]], dtype=torch.int32))
    state_group.first_blocks.zero_()

    for pos in (0, 127, 511, 512, 1024, 4095):
        slabs, slots = cache.state_slots(torch.tensor([pos, pos], dtype=torch.long))
        assert slabs.tolist() == [3, 5]
        assert slots.tolist() == [0, 1]

    buffers = arena.cache_storage_buffers(
        (
            (0, [(1, 0), (1, 1), (1, 2), (1, 3)]),
            (1, [(3, 0)]),
            (2, [(4, 0), (4, 1), (4, 2), (4, 3)]),
        ),
        prefix_length=4096,
    )
    assert len(buffers) == 9
    assert "recurrent_states" in buffers[4] and "target_hidden_states" in buffers[4]
    assert sum(tensor.numel() for tensor in buffers[5].values()) == geom.mtp_block_bytes
