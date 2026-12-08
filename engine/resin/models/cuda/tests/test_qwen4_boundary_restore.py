"""Tests for device-side ``block_copies`` execution via ``_StateExecution.restore``
and ``Qwen4CacheArena.block_storage``.

Exercises the real production ``Qwen4CacheGeometry``, ``Qwen4CacheArena`` (``cache.py``),
``_StateExecution`` (``resin/backend/cuda/state.py``), and ``copy_state`` / ``_copy_state``
Triton kernel (``resin/backend/cuda/state_triton.py``) to verify:

* copying a shared boundary target block copies EVERY target KV byte (all full layers
  including MTP) AND EVERY QSA index-key byte into the destination private block;
* subsequent writes to the destination block (e.g. MTP drafter overwriting position
  ``context - 1``) leave the shared source block untouched;
* concurrent STATE ``restore_copies`` and target ``block_copies`` execute cleanly together;
* out-of-bounds ``block_copies`` addresses or rows are rejected with ``ValueError``.

On CPU-only hosts Triton runs in interpreter mode (``TRITON_INTERPRET=1``).
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

CUDA = torch.cuda.is_available()
if not CUDA and "triton" not in sys.modules:
    os.environ.setdefault("TRITON_INTERPRET", "1")
pytest.importorskip("triton.language")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = torch.device("cuda" if CUDA and not INTERPRET else "cpu")
pytestmark = pytest.mark.skipif(
    not (CUDA or INTERPRET),
    reason="CUDA, or a CPU process where this module imports Triton first",
)

_MODELS = Path(__file__).resolve().parents[1]
_QWEN4 = _MODELS / "resin_models_cuda" / "qwen4"
_RESIN_CUDA = _MODELS.parents[1] / "resin" / "backend" / "cuda"


def _module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _CpuOrCudaStager:
    """Drop-in ``TensorStager`` that avoids ``pin_memory=True`` when no CUDA driver exists."""

    def __init__(self, device: torch.device) -> None:
        self.target_device = device

    def device(self, name: str, values: object, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(values, dtype=dtype, device=self.target_device)

    def output(self, name: str, source: torch.Tensor) -> torch.Tensor:
        return source.cpu()


@pytest.fixture
def boundary_runtime(monkeypatch):
    """Load real ``state_triton``, ``state``, ``slab`` helpers, ``config``, and ``cache``."""

    class _CacheGroupFamily:
        STATE = "STATE"

    class _CacheRetention:
        HISTORY = "HISTORY"

    class _CacheGroupLayout:
        def __init__(
            self,
            block_tokens,
            *,
            blocks_per_slab,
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

    class _BatchPhase:
        PREFILL = "PREFILL"
        DECODE = "DECODE"

    class _ForwardOutput:
        pass

    class _GraphInputError(ValueError):
        pass

    class _DeviceCompletion:
        pass

    class _CachePoolBinding:
        def __init__(self, layout, *, resource: str = ""):
            self.layout = layout
            self.resource = resource

    # Minimal resin package hierarchy so real state.py, state_triton.py, slab.py, and cache.py load cleanly.
    resin_pkg = _module(
        "resin",
        __path__=[],
        BatchPhase=_BatchPhase,
        CacheGroupFamily=_CacheGroupFamily,
        CacheGroupLayout=_CacheGroupLayout,
        CacheLayout=_CacheLayout,
        CacheRetention=_CacheRetention,
        ForwardOutput=_ForwardOutput,
    )
    backend_pkg = _module("resin.backend", __path__=[])
    cuda_pkg = _module("resin.backend.cuda", __path__=[str(_RESIN_CUDA)])
    monkeypatch.setitem(sys.modules, "resin", resin_pkg)
    monkeypatch.setitem(sys.modules, "resin.backend", backend_pkg)
    monkeypatch.setitem(sys.modules, "resin.backend.cuda", cuda_pkg)
    monkeypatch.setitem(
        sys.modules,
        "resin.backend.cache_storage",
        _module("resin.backend.cache_storage", layered_cache_buffers=None),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin.backend.plans",
        _module("resin.backend.plans", PagedCachePlan=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin.backend.resources",
        _module("resin.backend.resources", CachePoolBinding=_CachePoolBinding),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin.backend.cuda.completion",
        _module("resin.backend.cuda.completion", DeviceCompletion=_DeviceCompletion),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin.backend.cuda.failures",
        _module("resin.backend.cuda.failures", GraphInputError=_GraphInputError),
    )
    if DEVICE.type == "cuda":
        staging_mod = _load("resin.backend.cuda.staging", _RESIN_CUDA / "staging.py")
    else:
        staging_mod = _module("resin.backend.cuda.staging", TensorStager=_CpuOrCudaStager)
        monkeypatch.setitem(sys.modules, "resin.backend.cuda.staging", staging_mod)

    slab_mod = _load("resin.backend.cuda.slab", _RESIN_CUDA / "slab.py")
    state_triton_mod = _load("resin.backend.cuda.state_triton", _RESIN_CUDA / "state_triton.py")
    state_mod = _load("resin.backend.cuda.state", _RESIN_CUDA / "state.py")

    # Load real Qwen4 config, packing, cache.
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda",
        _module("resin_models_cuda", __path__=[str(_MODELS / "resin_models_cuda")]),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen4",
        _module("resin_models_cuda.qwen4", __path__=[str(_QWEN4)]),
    )
    monkeypatch.setitem(sys.modules, "resin_models_cuda.qwen3_5", _module("q35", __path__=[]))
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.qwen3_5.cache",
        _module("q35c", DeviceCache=type("_DeviceCache", (), {})),
    )
    config_mod = _load("resin_models_cuda.qwen4.config", _QWEN4 / "config.py")
    _load("resin_models_cuda.qwen4.packing", _QWEN4 / "packing.py")
    cache_mod = _load("resin_models_cuda.qwen4.cache", _QWEN4 / "cache.py")
    return SimpleNamespace(
        slab=slab_mod,
        state_triton=state_triton_mod,
        state=state_mod,
        config=config_mod,
        cache=cache_mod,
    )


def _small_config(config_mod):
    """Tiny Qwen4Config so ``Qwen4CacheArena`` stays small and fast in tests."""
    return config_mod.Qwen4Config(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=3,
        layer_types=("linear_attention", "full_attention", "full_attention"),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=2048,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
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
        indexer_head_dim=16,
        indexer_budget=32,
        indexer_compress_ratio=4,
        eos_token_id=63,
    )


def test_state_execution_restore_copies_target_kv_and_index_bytes(boundary_runtime):
    """``_StateExecution.restore`` copies every target KV + index-key byte of a boundary
    block from ``(src_slab, src_slot)`` to ``(dst_slab, dst_slot)`` while keeping the
    shared source block immutable when the destination is later mutated."""
    cfg = _small_config(boundary_runtime.config)
    geometry = boundary_runtime.cache.Qwen4CacheGeometry.from_config(
        cfg, include_mtp=True, state_block_tokens=512
    )
    assert geometry.full_layers == 3  # 2 target full layers + 1 MTP layer
    assert geometry.index_units >= 1
    layout = geometry.layout(slab_capacity=6)
    assert layout.groups[boundary_runtime.cache.TARGET_GROUP].private_boundary_block is True

    arena = boundary_runtime.cache.Qwen4CacheArena(
        DEVICE, layout, geometry, max_batch_size=2
    )
    assert arena.block_storage[boundary_runtime.cache.TARGET_GROUP].shape[2] == geometry.block_bytes

    src_slab, src_slot = 1, 0
    dst_slab, dst_slot = 2, min(1, geometry.target_blocks_per_slab - 1)
    state_src_slab, state_src_slot = 3, 0
    state_dst_slab, state_dst_slot = 4, 0

    # Fill the entire source target block (every KV layer including MTP, plus all index keys)
    # with deterministic non-zero finite-BF16 bytes (high byte < 0x7f avoids BF16 NaN),
    # and fill destination with a contrasting sentinel.
    gen = torch.Generator().manual_seed(123)
    src_bytes = torch.randint(1, 100, (geometry.block_bytes,), dtype=torch.uint8, generator=gen).to(
        DEVICE
    )
    dst_sentinel = torch.full((geometry.block_bytes,), 7, dtype=torch.uint8, device=DEVICE)
    block_view = arena.block_storage[boundary_runtime.cache.TARGET_GROUP]
    block_view[src_slab, src_slot].copy_(src_bytes)
    block_view[dst_slab, dst_slot].copy_(dst_sentinel)

    # Also populate a source STATE atom so both restore_copies and block_copies execute together.
    src_state = torch.randint(1, 255, (geometry.state_bytes,), dtype=torch.uint8, generator=gen).to(
        DEVICE
    )
    state_view = arena.state_blocks[boundary_runtime.cache.STATE_GROUP]
    state_view[state_src_slab, state_src_slot].copy_(src_state)
    state_view[state_dst_slab, state_dst_slot].zero_()

    # Snapshot expected KV and index-key slices of the source block before restore.
    src_unit_base = src_slab * geometry.slab_units + src_slot * geometry.block_units
    dst_unit_base = dst_slab * geometry.slab_units + dst_slot * geometry.block_units
    rows_per_unit = geometry.unit_elements // geometry.index_dim
    src_idx_base = (src_unit_base + geometry.full_layers) * rows_per_unit
    dst_idx_base = (dst_unit_base + geometry.full_layers) * rows_per_unit
    total_idx_rows = geometry.full_layers * boundary_runtime.cache.PAGE_TOKENS

    expected_keys = arena.keys[src_unit_base : src_unit_base + geometry.full_layers].clone()
    expected_vals = arena.values[src_unit_base : src_unit_base + geometry.full_layers].clone()
    expected_idx = arena.index_rows[src_idx_base : src_idx_base + total_idx_rows].clone()

    plan = SimpleNamespace(
        num_sequences=1,
        cache_groups=(
            SimpleNamespace(
                group_index=boundary_runtime.cache.TARGET_GROUP,
                state=None,
                block_copies=((0, src_slab, src_slot, dst_slab, dst_slot),),
            ),
            SimpleNamespace(
                group_index=boundary_runtime.cache.STATE_GROUP,
                state=SimpleNamespace(
                    restore_copies=((0, state_src_slab, state_src_slot),),
                    checkpoint_slots=(),
                ),
                block_slab_ids=np.array([state_dst_slab], dtype=np.int64),
                block_slotnums=np.array([state_dst_slot], dtype=np.int64),
                block_copies=(),
            ),
        ),
    )

    execution = boundary_runtime.state._StateExecution(plan, arena)
    execution.restore()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)

    # 1. Destination KV (all layers including MTP), index keys, and raw block bytes match source bit-for-bit.
    assert torch.equal(
        arena.keys[dst_unit_base : dst_unit_base + geometry.full_layers], expected_keys
    )
    assert torch.equal(
        arena.values[dst_unit_base : dst_unit_base + geometry.full_layers], expected_vals
    )
    assert torch.equal(
        arena.index_rows[dst_idx_base : dst_idx_base + total_idx_rows], expected_idx
    )
    assert torch.equal(state_view[state_dst_slab, state_dst_slot], src_state)

    # 2. Mutating the destination private block (simulating MTP writing position context - 1)
    #    must not alter the shared source block.
    mtp_layer = geometry.full_layers - 1
    arena.keys[dst_unit_base + mtp_layer, -1].zero_()
    arena.values[dst_unit_base + mtp_layer, -1].zero_()
    arena.index_rows[dst_idx_base + mtp_layer * boundary_runtime.cache.PAGE_TOKENS + 127].zero_()
    assert torch.equal(
        arena.keys[src_unit_base : src_unit_base + geometry.full_layers], expected_keys
    )
    assert torch.equal(
        arena.values[src_unit_base : src_unit_base + geometry.full_layers], expected_vals
    )
    assert torch.equal(
        arena.index_rows[src_idx_base : src_idx_base + total_idx_rows], expected_idx
    )


def test_state_execution_rejects_out_of_bounds_block_copy(boundary_runtime):
    cfg = _small_config(boundary_runtime.config)
    geometry = boundary_runtime.cache.Qwen4CacheGeometry.from_config(
        cfg, include_mtp=True, state_block_tokens=512
    )
    layout = geometry.layout(slab_capacity=4)
    arena = boundary_runtime.cache.Qwen4CacheArena(
        DEVICE, layout, geometry, max_batch_size=2
    )
    bad_plan = SimpleNamespace(
        num_sequences=1,
        cache_groups=(
            SimpleNamespace(
                group_index=boundary_runtime.cache.TARGET_GROUP,
                state=None,
                block_copies=((0, 0, 0, 1, 0),),  # slab 0 is invalid for block_copies
            ),
        ),
    )
    with pytest.raises(ValueError, match="block copy address"):
        boundary_runtime.state._StateExecution(bad_plan, arena)
