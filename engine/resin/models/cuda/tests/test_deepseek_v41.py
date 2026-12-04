"""V4.1 configuration, shared source-page ownership, and checkpoint transforms."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from resin import Parallelism
from resin.backend.cuda.parallel import TensorParallelContext, TensorParallelLayout
from resin.backend.cuda.slab import DevicePageGroup
from resin.backend.plans import PagedCachePlan
from resin.models.deepseek_v41.config import DeepSeekV41Config
from resin_models_cuda.deepseek_v41.cache import CacheArena, CacheGeometry
from resin_models_cuda.deepseek_v41.checkpoint import DEFAULT_REVISION
from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner
from resin_models_cuda.deepseek_v41.weights import _attention_shard

FIXTURES = Path(__file__).with_name("fixtures") / "deepseek_v41"


def test_official_checkpoint_geometry_and_distinct_draft_experts():
    config = DeepSeekV41Config.from_hugging_face(
        json.loads((FIXTURES / "config.json").read_text())
    )
    config.validate_tensor_parallel(1)
    for tp in (2, 4, 8):
        with pytest.raises(ValueError, match="one KV head"):
            config.validate_tensor_parallel(tp)
    assert config.hidden_size == 5120
    assert config.kv_owner(19) == 14
    assert config.kv_owner(39) == 20
    assert config.index_owner(39) == 36
    assert config.dspark_target_layer_ids == (37, 38, 39)
    assert DEFAULT_REVISION == "1bae0e1088993b9b82de08f59de5be5a34e42170"
    inference = json.loads((FIXTURES / "inference.json").read_text())
    assert inference["n_routed_experts"] == 384
    assert inference["dspark_n_routed_experts"] == 128
    assert inference["dspark_n_activated_experts"] == 3
    geometry = CacheGeometry.build(
        SimpleNamespace(**inference), prefill_chunk_size=4096
    )
    arena = CacheArena("meta", geometry.layout(140), geometry)
    groups, parent = [], 1
    for group, (count, packing) in enumerate(
        zip((34, 1024, 33, 34), geometry.packings)
    ):
        groups.append(
            (
                0 if group == 1 else 1024 - count,
                [(parent + i // packing, i % packing) for i in range(count)],
            )
        )
        parent += (count + packing - 1) // packing
    views = iter(arena.cache_storage_buffers(groups, prefix_length=131072))
    totals = [
        sum(view.nbytes for _ in addresses for view in next(views).values())
        for _, addresses in groups
    ]
    assert totals == [2_928_816, 1024 * 113_920, 24_576, 32]


@pytest.mark.parametrize("argument", ["tensor_parallel", "parallel_groups"])
def test_deepseek_rejects_query_only_tp_before_cuda_or_checkpoint_access(
    monkeypatch, argument
):
    def unexpected(*args, **kwargs):
        raise AssertionError(
            "unsupported attention TP must fail before CUDA or checkpoint access"
        )

    from resin.backend.cuda.runner import CudaRunner

    monkeypatch.setattr(CudaRunner, "__init__", unexpected)
    monkeypatch.setattr(DeepSeekV41CudaRunner, "_checkpoint", unexpected)
    value = (
        TensorParallelContext(
            TensorParallelLayout(size=2), Mock(spec=torch.distributed.ProcessGroup)
        )
        if argument == "tensor_parallel"
        else SimpleNamespace(topology=Parallelism(world_size=2, attn_tp=2))
    )
    options: dict[str, Any] = {argument: value}
    with pytest.raises(ValueError, match="attn_tp"):
        DeepSeekV41CudaRunner(".", max_seq_len=128, device="cuda:0", **options)
    assert not DeepSeekV41CudaRunner.parallelism_capabilities.attn_tp
    DeepSeekV41CudaRunner.parallelism_capabilities.validate(
        Parallelism(world_size=8, attn_dp=4, ep=4), model="DeepSeek"
    )


@pytest.mark.parametrize(
    "parallelism",
    [
        None,
        Parallelism(world_size=4, attn_dp=4, ep=2),
        Parallelism(world_size=4, attn_dp=2, ep=4),
    ],
)
def test_mega_moe_rejects_unsupported_mesh_before_cuda(monkeypatch, parallelism):
    from resin.backend.cuda.runner import CudaRunner

    def unexpected(*args, **kwargs):
        raise AssertionError("unsupported mega-MoE mesh reached CUDA initialization")

    monkeypatch.setattr(CudaRunner, "__init__", unexpected)
    with pytest.raises(ValueError, match="explicit parallel groups|ADP=EP"):
        DeepSeekV41CudaRunner(
            ".",
            max_seq_len=128,
            device="cuda:0",
            expert_backend="deepgemm",
            parallel_groups=None
            if parallelism is None
            else cast(Any, SimpleNamespace(topology=parallelism)),
        )


@pytest.mark.parametrize(
    "change",
    [
        {"compress_ratios": [0, 4, 128] * 15},
        {"kv_source_layer_ids": [2, 14, 8, 20]},
        {"kv_source_layer_ids": [8, 14, 20]},
        {"engram_num_embeddings": [1]},
    ],
)
def test_incompatible_source_geometry_fails_before_allocating_weights(change):
    values = json.loads((FIXTURES / "config.json").read_text())
    values["text_config"].update(change)
    with pytest.raises(ValueError):
        DeepSeekV41Config.from_hugging_face(values)


def _args():
    return SimpleNamespace(
        n_layers=5,
        n_mtp_layers=1,
        dspark_block_size=4,
        compress_ratios=(0, 2, 2, 1, 1, 0),
        kv_source_layers=(1, 3),
        window_size=128,
        head_dim=512,
    )


def _cache(batch_size=1):
    geometry = CacheGeometry.build(_args(), prefill_chunk_size=32)
    arena = CacheArena("cpu", geometry.layout(8), geometry)
    groups = tuple(
        DevicePageGroup(
            torch.tensor([[i + 1, i + 5]], dtype=torch.int32).repeat(batch_size, 1),
            torch.zeros(batch_size, 2, dtype=torch.int32),
            torch.zeros(batch_size, dtype=torch.int32),
        )
        for i in range(4)
    )
    return arena, arena._make_graph_cache(groups)


def test_shared_kv_and_index_pages_alias_only_their_declared_source():
    arena, cache = _cache()
    positions = torch.tensor([[0, 1, 2, 127, 128, 129]])
    assert torch.equal(
        cache.compressed_rows(1, 2, positions), cache.compressed_rows(2, 2, positions)
    )
    assert torch.equal(
        cache.compressed_rows(3, 1, positions), cache.compressed_rows(4, 1, positions)
    )
    assert not torch.equal(
        cache.compressed_rows(1, 2, positions), cache.compressed_rows(3, 1, positions)
    )
    # Shared source KV and its keys occupy disjoint bytes in the same slab.
    rows = cache.compressed_rows(1, 2, positions).long()
    packed, keys = cache.compressed_cache(1), cache.index_cache(1)
    pages = (rows // packed.shape[1]).unique()
    packed[pages] = 2
    keys[pages] = 3
    assert (cache.compressed_cache(2)[pages] == 2).all()
    assert (cache.index_cache(2)[pages] == 3).all()
    for view in (cache.compressed_cache, cache.index_cache):
        assert view(1).storage_offset() == view(2).storage_offset()
        assert view(1).storage_offset() != view(3).storage_offset()
    assert arena.geometry.bytes_per_parent < 2 << 20


def test_compressor_and_ngram_rows_use_disjoint_slabs_and_exact_token_offsets():
    _, cache = _cache()
    positions = torch.tensor([[0, 1, 2, 127, 128, 129]])
    values, scores = cache.compressor_rows(1, positions)
    cache.compressor_values[values] = 7
    cache.compressor_values[scores] = 11
    token_rows = cache.token_rows(positions)
    cache.token_values[token_rows] = positions + 123
    assert cache.token_values[token_rows].tolist() == (positions + 123).tolist()
    assert (cache.compressor_values[values] == 7).all()
    assert (cache.compressor_values[scores] == 11).all()
    assert torch.equal(values[:, 1:3] - values[:, :2], torch.tensor([[2, 2]]))


def test_window_guard_bands_preserve_draft_and_ngram_predecessors():
    geometry = CacheGeometry.build(_args(), prefill_chunk_size=32)
    groups = geometry.layout(32).groups
    assert len(groups) == 4
    assert groups[0].read_window_tokens == 129
    assert groups[2].read_window_tokens == 2
    assert groups[3].read_window_tokens == 4
    assert all(
        group.window_tokens - group.read_window_tokens + 1 == 32
        for group in (groups[0], groups[2], groups[3])
    )
    assert geometry.compressed_offsets[1] == geometry.compressed_offsets[2]
    assert geometry.compressed_offsets[3] == geometry.compressed_offsets[4]


def test_pinned_cache_packing_does_not_inflate_parent_or_b256_budget():
    args = SimpleNamespace(**json.loads((FIXTURES / "inference.json").read_text()))
    geometry = CacheGeometry.build(args, prefill_chunk_size=128, max_batch_size=256)
    assert geometry.packings == (1, 16, 1, 2048)
    assert geometry.bytes_per_parent == 3_244_032
    assert geometry.graph_scratch_parents == 530
    layout = geometry.layout(4096)
    # The first speculative decode crosses the 4096-token compressed-page edge.
    resident = layout.estimated_parent_count([4101] * 256)
    assert resident == 1809
    assert (
        resident + 1 + geometry.graph_scratch_parents
    ) * geometry.bytes_per_parent == 7_591_034_880


@pytest.mark.parametrize(
    "group", range(4), ids=["window", "compressed_and_index", "compressor", "tokens"]
)
def test_pinned_packed_children_hold_every_physical_view_without_overlap(group):
    args = SimpleNamespace(**json.loads((FIXTURES / "inference.json").read_text()))
    geometry = CacheGeometry.build(args, prefill_chunk_size=128)
    arena = CacheArena("cpu", geometry.layout(3), geometry)
    packing = geometry.packings[group]
    table = DevicePageGroup(
        torch.ones(packing, 1, dtype=torch.int32),
        torch.arange(packing, dtype=torch.int32)[:, None],
        torch.zeros(packing, dtype=torch.int32),
    )
    cache = arena._make_graph_cache((table,) * 4)
    positions = torch.arange(128)[None].expand(packing, -1)
    spans = []

    def record(indices, width):
        starts = indices.flatten().unique().long() * width
        spans.append(torch.stack((starts, starts + width), -1))

    def record_packed(view, indices):
        indices = indices.flatten().unique().long()
        starts = (
            view.storage_offset()
            + indices.div(view.shape[1], rounding_mode="floor") * view.stride(0)
            + indices.remainder(view.shape[1]) * view.stride(1)
        )
        spans.append(torch.stack((starts, starts + view.shape[-1]), -1))

    if group == 0:
        for layer in range(geometry.attention_layers):
            record_packed(cache.window_cache(layer), cache.window_rows(positions))
        payload_bytes = 43 * 128 * 528
    elif group == 1:
        for layer in geometry.kv_sources:
            rows = cache.compressed_rows(layer, geometry.ratios[layer], positions)
            record_packed(cache.compressed_cache(layer), rows)
            record_packed(cache.index_cache(layer), rows)
        payload_bytes = (3 * 64 + 128) * (288 + 68)
    elif group == 2:
        for layer in geometry.compressor_sources:
            for rows in cache.compressor_rows(layer, positions):
                record(rows, 2048)
        payload_bytes = 3 * 128 * 2 * 2048
    else:
        record(cache.token_rows(positions), 8)
        payload_bytes = 128 * 8
    ranges = torch.cat(spans)
    ranges = ranges[ranges[:, 0].argsort()]
    assert (ranges[1:, 0] >= ranges[:-1, 1]).all()
    parent_bytes = geometry.bytes_per_parent
    offsets = ranges - parent_bytes  # All children use physical parent 1.
    stride = parent_bytes // packing
    assert stride % (2048 if group == 2 else 8) == 0
    assert offsets.min() >= 0 and offsets.max() <= parent_bytes
    slots = offsets[:, 0] // stride
    assert (offsets[:, 1] <= (slots + 1) * stride).all()
    assert torch.equal(slots.unique(), torch.arange(packing))
    payloads = torch.zeros(packing, dtype=torch.int64).index_add_(
        0, slots, ranges[:, 1] - ranges[:, 0]
    )
    assert payloads.eq(payload_bytes).all()


def test_batched_graph_capture_reserves_disjoint_writable_scratch_children():
    geometry = CacheGeometry.build(_args(), prefill_chunk_size=32, max_batch_size=4)
    arena = CacheArena("cpu", geometry.layout(8), geometry)
    cache = arena.graph_cache(4, 256)
    capture = arena.graph_shape_capture_inputs(4, 256)
    storage_pointer = arena.storage.data_ptr()
    for name, target in arena.graph_device_inputs(cache).items():
        assert isinstance(target, torch.Tensor)
        target.copy_(torch.tensor(capture[name]).view_as(target))
    # Each family has private writable children for all four batch rows, even
    # with identical dummy positions and different balanced-expert outputs.
    addresses = [
        arena._graph_padding_address(group, row)
        for group in range(4)
        for row in range(4)
    ]
    by_group = [addresses[group * 4 : (group + 1) * 4] for group in range(4)]
    assert all(len(set(group)) == 4 for group in by_group)
    assert all(parent > arena.layout.parent_capacity for parent, _ in addresses)
    assert (
        len({parent for parent, _ in addresses})
        == geometry.graph_scratch_parents - geometry.guard_parents
    )
    assert (
        arena.storage.shape[0]
        == arena.layout.parent_capacity + 1 + geometry.graph_scratch_parents
    )
    assert {parent for parent, _ in by_group[0]}.isdisjoint(
        parent for parent, _ in by_group[1]
    )
    positions = torch.tensor([[2, 3]]).expand(4, -1)
    rows = (
        (cache.compressor_values, cache.compressor_rows(1, positions)[0]),
        (cache.token_values, cache.token_rows(positions)),
    )
    arena.storage.zero_()
    for pool, indices in rows:
        values = torch.arange(1, 5, dtype=pool.dtype)[:, None].expand_as(indices)
        unique, inverse = indices.flatten().unique(return_inverse=True)
        # Compressor/KV ratio2 shares consecutive positions within a row;
        # no physical address may be shared by different batch rows.
        owners = torch.arange(4)[:, None].expand_as(indices).flatten()
        assert all(
            owners[inverse == i].unique().numel() == 1 for i in range(len(unique))
        )
        values = values.flatten()
        if pool.ndim == 2:
            values = values[:, None].expand(-1, pool.shape[1])
        pool.index_copy_(0, indices.flatten().long(), values)
        actual = pool[indices.long()]
        expected = (
            torch.arange(1, 5, dtype=pool.dtype)
            .reshape(4, *([1] * (actual.ndim - 1)))
            .expand_as(actual)
        )
        torch.testing.assert_close(actual, expected)
    for packed, indices in (
        (cache.window_cache(0), cache.window_rows(positions)),
        (cache.compressed_cache(1), cache.compressed_rows(1, 2, positions)),
    ):
        pages, offsets = (
            indices.long().div(packed.shape[1], rounding_mode="floor"),
            indices.long() % packed.shape[1],
        )
        values = torch.arange(1, 5, dtype=torch.uint8)[:, None, None].expand(
            4, 2, packed.shape[-1]
        )
        packed[pages, offsets, 0] = values
        assert torch.equal(packed[pages, offsets, 0], values)
    assert not arena.storage[: arena.layout.parent_capacity + 1].count_nonzero()
    arena.reset_scratch()
    assert not arena.storage.count_nonzero()
    assert arena.storage.data_ptr() == storage_pointer


def test_graph_replay_padding_uses_its_own_reserved_scratch_children():
    geometry = CacheGeometry.build(_args(), prefill_chunk_size=32, max_batch_size=4)
    arena = CacheArena("cpu", geometry.layout(8), geometry)
    cache = arena.graph_cache(4, 256)
    plan = cast(
        PagedCachePlan,
        SimpleNamespace(
            rows=1,
            groups=tuple(
                SimpleNamespace(
                    block_slabs=lambda row: np.array([1], dtype=np.uint32),
                    block_slots=lambda row: np.array([0], dtype=np.uint32),
                    block_table_start_indices=np.array([0], dtype=np.uint32),
                )
                for _ in range(4)
            ),
        ),
    )
    replay = arena.graph_plan_inputs(cache, plan)
    for group in range(4):
        parents, slots = (
            np.asarray(replay[f"cache.{group}.parent_ids"]),
            np.asarray(replay[f"cache.{group}.child_slots"]),
        )
        assert parents[0, 0] == 1
        assert (parents[0, 1:] == 0).all()  # Absent live history stays invalid.
        for row in range(1, 4):
            parent, slot = arena._graph_padding_address(group, row)
            assert (parents[row] == parent).all()
            assert (slots[row] == slot).all()
    with pytest.raises(ValueError, match="scratch capacity"):
        arena.graph_shape_capture_inputs(5, 256)


def test_markov_checkpoint_weights_shard_by_row():
    weight = torch.arange(64 * 64).reshape(64, 64)
    for name in ("embed", "head"):
        shard = _attention_shard(weight, f"mtp.2.markov_head.{name}.weight", 1, 2)
        assert torch.equal(shard, weight[32:])


def test_token_history_addresses_remain_int64_above_sixteen_gibibytes():
    from dataclasses import replace

    from resin_models_cuda.deepseek_v41.cache import DeviceCache

    geometry = CacheGeometry.build(_args(), prefill_chunk_size=32)
    # No giant allocation: only compute the address of a high physical slab.
    geometry = replace(geometry, parent_bytes=8192 * 1024, packings=(1, 8, 2, 4096))
    groups = tuple(
        DevicePageGroup(
            torch.tensor([[4096]], dtype=torch.int32),
            torch.tensor([[7]], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
        )
        for _ in range(4)
    )
    cache = DeviceCache(geometry, groups, torch.empty(0, dtype=torch.uint8))
    actual = cache.token_rows(torch.tensor([[0, 127]]))
    expected = 4096 * 8192 * 128 + 7 * (8192 * 128 // 4096)
    assert actual.dtype == torch.int64
    assert actual.tolist() == [[expected, expected + 127]]
    assert actual.min() > 2**32


def test_fp8_index_geometry_keeps_the_slab_and_names_its_host_region(monkeypatch):
    """index_format="fp8" (vllm_indexer.py): 132 B keys in 64-key blocks fit the FP4 geometry's parent slab, every
    compressed page stride is whole 8448 B blocks, the FP8 compressed pages export their index bytes under their own
    host region name, and the format comes only from the explicit argument (never from ARC_HOPPER_INDEXER)."""
    monkeypatch.setenv("ARC_HOPPER_INDEXER", "vllm")
    args = SimpleNamespace(**json.loads((FIXTURES / "inference.json").read_text()))
    fp4 = CacheGeometry.build(args, prefill_chunk_size=128)
    fp8 = CacheGeometry.build(args, prefill_chunk_size=128, index_format="fp8")
    assert fp4.index_format == "fp4"
    assert fp8.packings == fp4.packings == (1, 16, 1, 2048)
    assert fp8.parent_bytes == fp4.parent_bytes == 3_244_032
    assert fp8.parent_bytes // fp8.packings[1] % 8448 == 0
    assert fp8.index_blocks_per_page == 24
    # C2 sources 2, 8, 14 hold 64 keys (one block) per page, C1 source 20 holds 128 (two)
    assert [fp8.index_offsets[i] for i in (2, 8, 14, 20)] == [
        92_160 + 8448 * i for i in range(4)
    ]
    with pytest.raises(ValueError, match="index_format"):
        CacheGeometry.build(args, prefill_chunk_size=128, index_format="fp6")

    table = DevicePageGroup(
        torch.ones(1, 2, dtype=torch.int32),
        torch.tensor([[0, 5]], dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
    )
    cache = CacheArena("cpu", fp8.layout(3), fp8)._make_graph_cache((table,) * 4)
    blocks, per_page = cache.index_blocks(24)  # a C1 consumer reads layer 20's keys
    assert per_page == 24
    assert blocks.shape[1:] == (64, 1, 132) and blocks.stride()[:2] == (8448, 132)
    page = 16 + 5  # parent 1, slot 5
    first, second = blocks[page * 24], blocks[page * 24 + 1]
    assert first.storage_offset() == 3_244_032 + 5 * 202_752 + fp8.index_offsets[20]
    assert second.storage_offset() - first.storage_offset() == 8448
    with pytest.raises(ValueError, match="index_blocks"):
        cache.index_cache(20)
    fp4_cache = CacheArena("cpu", fp4.layout(3), fp4)._make_graph_cache((table,) * 4)
    with pytest.raises(ValueError, match="index_cache"):
        fp4_cache.index_blocks(20)

    # 3 C2 sources x 64 keys + 1 C1 source x 128 keys per compressed page
    for geometry, name, row in ((fp4, "index", 68), (fp8, "index_fp8", 132)):
        arena = CacheArena("meta", geometry.layout(3), geometry)
        (regions,) = arena.cache_storage_buffers(
            [(0, []), (0, [(1, 5)])], prefix_length=128
        )
        assert sorted(regions) == sorted(("kv", name))
        assert regions["kv"].nbytes == 92_160
        assert regions[name].nbytes == (3 * 64 + 128) * row


@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (10, 0)])
def test_fp8_index_format_is_checked_against_the_device_when_the_runner_is_built(
    monkeypatch, capability
):
    """index_format "fp8" runs DeepGEMM's sm_90 kernels: check_index_format accepts it on sm_90 only, FP4 anywhere,
    and rejects unknown formats."""
    from resin_models_cuda.deepseek_v41 import vllm_indexer

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    assert vllm_indexer.check_index_format("fp4", "cuda:0") == "fp4"
    if capability[0] == 9:
        assert vllm_indexer.check_index_format("fp8", "cuda:0") == "fp8"
    else:
        with pytest.raises(RuntimeError, match="Hopper only"):
            vllm_indexer.check_index_format("fp8", "cuda:0")
    with pytest.raises(ValueError, match="index_format"):
        vllm_indexer.check_index_format("", "cuda:0")


def _ranks_agree(inputs, agree):
    """Run `agree(*inputs[rank], all_reduce_min)` on one daemon thread per rank with an in-place MIN all-reduce
    across the threads; returns each rank's result or exception. A rank that skips or repeats the collective breaks
    the barrier after 10 s (BrokenBarrierError in every rank's result) instead of hanging the test."""
    import threading

    count = len(inputs)
    barrier = threading.Barrier(count, timeout=10)
    slots, results = [None] * count, [None] * count

    def run(rank):
        def all_reduce_min(tensor):
            slots[rank] = tensor.clone()
            barrier.wait()
            tensor.copy_(torch.stack(slots).amin(0))
            barrier.wait()

        try:
            results[rank] = agree(*inputs[rank], all_reduce_min)
        except Exception as error:  # noqa: BLE001
            results[rank] = error

    threads = [
        threading.Thread(target=run, args=(rank,), daemon=True) for rank in range(count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads), "an agreement rank hung"
    return results


def test_rank_invariant_settings_raise_on_every_rank_when_the_index_format_differs():
    from resin_models_cuda.deepseek_v41.cuda import (
        agree_across_ranks,
        rank_invariant_settings,
    )

    assert agree_across_ranks((3, 0, 7)) == ((3, 0, 7), (3, 0, 7))
    assert _ranks_agree([((1, 5),), ((4, 2),), ((2, 9),)], agree_across_ranks) == [
        ((1, 2), (4, 9))
    ] * 3
    assert _ranks_agree([("fp8",)] * 4, rank_invariant_settings) == [("fp8", False, "tilelang")] * 4
    mixed = _ranks_agree([("fp4",), ("fp8",), ("fp4",), ("fp4",)], rank_invariant_settings)
    assert all(
        isinstance(error, RuntimeError) and "index-K format" in str(error)
        for error in mixed
    )
    assert rank_invariant_settings("fp4") == ("fp4", False, "tilelang")  # one rank: no collective


@pytest.mark.parametrize(
    "selected,available,expected",
    [
        ((1, 1, 1, 1), (1, 1, 1, 1), True),
        ((1, 1, 1, 1), (1, 1, 0, 1), False),  # one rank's import failed
        ((1, 0, 1, 1), (1, 0, 1, 1), "raise"),  # one rank set ARC_HOPPER_ATTN_PREFILL=native
        ((0, 0, 0, 0), (0, 0, 0, 0), False),
    ],
)
def test_vllm_prefill_path_is_agreed_on_every_rank(selected, available, expected):
    """vLLM's prefill attention runs on every rank or on none: a rank that cannot import it turns it off
    everywhere and every rank warns; ranks whose ARC_HOPPER_ATTN_PREFILL differs raise on every rank."""
    import warnings

    from resin_models_cuda.deepseek_v41.cuda import rank_invariant_settings

    def agree(prefill_selected, prefill_available, all_reduce_min):
        return rank_invariant_settings(
            "fp4",
            all_reduce_min,
            prefill_selected=bool(prefill_selected),
            prefill_available=bool(prefill_available),
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = _ranks_agree(list(zip(selected, available)), agree)
    warned = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    if expected == "raise":
        assert all(
            isinstance(error, RuntimeError) and "prefill attention path" in str(error)
            for error in results
        )
        assert not warned
        return
    assert results == [("fp4", expected, "tilelang")] * 4
    assert len(warned) == (4 if all(selected) and not expected else 0)


def test_hopper_prefill_follows_the_agreement_not_the_local_import(monkeypatch):
    from resin_models_cuda.deepseek_v41 import hopper

    def prefill():
        return "vllm prefill"

    monkeypatch.setattr(hopper, "is_hopper", lambda device=None: True)
    monkeypatch.setattr(hopper, "_vllm_prefill", lambda: prefill)
    monkeypatch.setattr(hopper, "_vllm_prefill_agreed", None)
    assert hopper.vllm_prefill_attention("cuda:0") is prefill  # no runner agreement yet
    hopper.set_vllm_prefill_agreed(False)
    assert hopper.vllm_prefill_attention("cuda:0") is None  # imported here, off on some rank
    hopper.set_vllm_prefill_agreed(True)
    assert hopper.vllm_prefill_attention("cuda:0") is prefill


def test_fp8_logits_budget_is_validated_on_every_rank_at_load(monkeypatch):
    """An invalid ARC_VLLM_INDEXER_MAX_LOGITS_MB fails the FP8 runner's load-time agreement on every rank, not the
    first FP8 prefill; FP4 runners pass 0 and never read it."""
    from resin_models_cuda.deepseek_v41 import vllm_indexer
    from resin_models_cuda.deepseek_v41.cuda import rank_invariant_settings

    for raw, expected in ((None, 512), ("256", 256), ("0", -1), ("-8", -1), ("lots", -1)):
        if raw is None:
            monkeypatch.delenv("ARC_VLLM_INDEXER_MAX_LOGITS_MB", raising=False)
        else:
            monkeypatch.setenv("ARC_VLLM_INDEXER_MAX_LOGITS_MB", raw)
        assert vllm_indexer.logits_budget_mb() == expected

    def agree(index_format, budget, all_reduce_min):
        return rank_invariant_settings(index_format, all_reduce_min, logits_budget_mb=budget)

    results = _ranks_agree([("fp8", 512), ("fp8", -1), ("fp8", 512)], agree)
    assert all(isinstance(error, ValueError) for error in results)
    assert _ranks_agree([("fp8", 512)] * 3, agree) == [("fp8", False, "tilelang")] * 3
    assert _ranks_agree([("fp4", 0)] * 3, agree) == [("fp4", False, "tilelang")] * 3
    # Valid but different budgets also fail on every rank (512 against 1024 used to agree).
    mixed = _ranks_agree([("fp8", 512), ("fp8", 1024), ("fp8", 512)], agree)
    assert all(isinstance(error, RuntimeError) and "logits budget" in str(error) for error in mixed)
    assert [a.logits_budget_mb for a in _ranks_agree([("fp8", 256)] * 3, agree)] == [256] * 3

    # The FP8 prefill reads the agreed budget, not the local environment.
    monkeypatch.setenv("ARC_VLLM_INDEXER_MAX_LOGITS_MB", "1024")
    monkeypatch.setattr(vllm_indexer, "_logits_budget_agreed", None)
    assert vllm_indexer.logits_budget_bytes() == 1024 << 20
    vllm_indexer.set_logits_budget_agreed(256)
    assert vllm_indexer.logits_budget_bytes() == 256 << 20


def test_candidate_scoring_setting_is_agreed_on_every_rank():
    """ARC_INDEXER_CANDIDATE_SCORING / ARC_INDEXER_CANDIDATE_MIN_KEYS (candidate_index): invalid on any rank, or
    different between ranks, raises on every rank at load; off and 0 by default."""
    from resin_models_cuda.deepseek_v41.cuda import rank_invariant_settings

    def agree(enabled, min_keys, all_reduce_min):
        return rank_invariant_settings("fp8", all_reduce_min, logits_budget_mb=512, candidate_scoring=enabled,
                                       candidate_min_keys=min_keys)

    agreed = _ranks_agree([(1, 4096)] * 3, agree)
    assert [(a.candidate_scoring, a.candidate_min_keys) for a in agreed] == [(True, 4096)] * 3
    assert agreed[0] == ("fp8", False, "tilelang")
    invalid = _ranks_agree([(1, 4096), (-1, 4096), (1, 4096)], agree) + _ranks_agree([(0, 0), (0, -1)], agree)
    assert all(isinstance(e, ValueError) and "ARC_INDEXER_CANDIDATE_SCORING" in str(e) for e in invalid)
    split = _ranks_agree([(1, 4096), (0, 4096), (1, 4096)], agree) + _ranks_agree([(1, 4096), (1, 8192)], agree)
    assert all(isinstance(e, RuntimeError) and "candidate scoring" in str(e) for e in split)
    default = rank_invariant_settings("fp8")
    assert (default.candidate_scoring, default.candidate_min_keys) == (False, 0)


@pytest.mark.parametrize("value,selected", [(None, True), ("vllm", True), ("native", False)])
def test_unset_prefill_setting_selects_vllm_prefill(monkeypatch, value, selected):
    """Gate batch 3: vLLM's prefill attention is the default, so an unset ARC_HOPPER_ATTN_PREFILL counts as
    selected in the rank agreement; only an explicit "native" deselects it."""
    from resin_models_cuda.deepseek_v41 import hopper

    if value is None:
        monkeypatch.delenv("ARC_HOPPER_ATTN_PREFILL", raising=False)
    else:
        monkeypatch.setenv("ARC_HOPPER_ATTN_PREFILL", value)
    assert hopper.vllm_prefill_selected() is selected


def test_conflicting_prefill_settings_raise_on_every_rank():
    """One rank with ARC_HOPPER_ATTN_PREFILL=native among ranks with it unset (selected) raises on every rank, even
    when every rank could import vLLM's prefill; a rank that only lacks the module falls back with a warning."""
    import warnings

    from resin_models_cuda.deepseek_v41.cuda import rank_invariant_settings

    def agree(selected, available, all_reduce_min):
        return rank_invariant_settings(
            "fp4", all_reduce_min, prefill_selected=selected, prefill_available=available
        )

    conflicting = _ranks_agree([(True, True), (True, True), (False, True)], agree)
    assert all(
        isinstance(error, RuntimeError) and "ARC_HOPPER_ATTN_PREFILL" in str(error)
        for error in conflicting
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        missing = _ranks_agree([(True, True), (True, False), (True, True)], agree)
    assert missing == [("fp4", False, "tilelang")] * 3
    assert sum(issubclass(w.category, RuntimeWarning) for w in caught) == 3


def test_a_rank_that_skips_the_agreement_fails_instead_of_hanging():
    """The threaded harness itself: a rank that never joins the collective breaks the barrier on its peers."""
    import threading

    from resin_models_cuda.deepseek_v41.cuda import rank_invariant_settings

    def agree(skip, all_reduce_min):
        return rank_invariant_settings("fp4", None if skip else all_reduce_min)

    results = _ranks_agree([(False,), (True,), (False,)], agree)
    assert results[1] == ("fp4", False, "tilelang")
    assert all(
        isinstance(error, threading.BrokenBarrierError)
        for error in (results[0], results[2])
    )


@pytest.mark.parametrize(
    "selected,status,expected",
    [
        (("sgl",) * 4, (1,) * 4, "sgl"),
        (("sgl",) * 4, (1, 1, 0, 1), "tilelang"),  # one rank cannot load the fork
        (("tilelang",) * 4, (1,) * 4, "tilelang"),
        (("sgl", "tilelang", "sgl", "sgl"), (1,) * 4, "raise"),
        (("sgl", None, "sgl", "sgl"), (1, 0, 1, 1), "invalid"),  # one rank's value is not a backend
        (("sgl",) * 4, (1, -1, 1, 1), "refused"),  # one rank's fork build would share DeepGEMM's runtime
    ],
)
def test_fp8_gemm_backend_is_agreed_on_every_rank(selected, status, expected):
    """ARC_HOPPER_FP8_GEMM runs on every rank or on none: a rank that cannot run the selected backend turns it off
    everywhere (every rank warns); ranks that selected different backends, a rank whose value is not a backend, or a
    rank that refuses the backend raise on every rank after the collective."""
    import warnings

    from resin_models_cuda.deepseek_v41.cuda import rank_invariant_settings

    def agree(backend, rank_status, all_reduce_min):
        return rank_invariant_settings("fp4", all_reduce_min, fp8_gemm=backend, fp8_gemm_status=rank_status)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = _ranks_agree(list(zip(selected, status)), agree)
    warned = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    if expected in ("raise", "invalid", "refused"):
        error_type = ValueError if expected == "invalid" else RuntimeError
        assert all(isinstance(error, error_type) and "ARC_HOPPER_FP8_GEMM" in str(error) for error in results)
        assert expected != "refused" or all("refused" in str(error) for error in results)
        assert not warned
        return
    assert results == [("fp4", False, expected)] * 4
    assert len(warned) == (4 if expected != selected[0] else 0)


def test_hopper_fp8_gemm_follows_the_agreement_not_the_local_selection(monkeypatch):
    from resin_models_cuda.deepseek_v41 import hopper

    monkeypatch.setenv("ARC_HOPPER_FP8_GEMM", "cutlass")
    with pytest.raises(ValueError, match="ARC_HOPPER_FP8_GEMM"):
        hopper.fp8_gemm_selected()
    assert hopper.fp8_gemm_local() == (None, 0)  # the agreement raises it on every rank instead
    monkeypatch.delenv("ARC_HOPPER_FP8_GEMM")
    assert hopper.fp8_gemm_local() == ("tilelang", 1)
    monkeypatch.setattr(hopper, "fp8_gemm_available", lambda backend: True)
    monkeypatch.setattr(hopper, "fp8_gemm_refusal", lambda backend: None)
    monkeypatch.setenv("ARC_HOPPER_FP8_GEMM", "sgl")
    try:
        assert hopper.fp8_gemm_local() == ("sgl", 1)
        assert hopper.fp8_gemm_backend() == "sgl"  # no runner agreement yet
        hopper.set_fp8_gemm_agreed("tilelang")
        assert hopper.fp8_gemm_backend() == "tilelang"  # selected here, unavailable on some rank
        hopper.set_fp8_gemm_agreed(None)
        monkeypatch.setattr(hopper, "fp8_gemm_refusal", lambda backend: "shares DeepGEMM's runtime")
        assert hopper.fp8_gemm_local() == ("sgl", -1)
        with pytest.raises(RuntimeError, match="refused"):
            hopper.fp8_gemm_backend()
    finally:
        hopper.set_fp8_gemm_agreed(None)


def _deep_gemm_like_library(directory, flags):
    """A shared library holding a C++17 inline variable deep_gemm::jit, as DeepGEMM's host library does, built with
    the system g++ and `flags`; `runtime_address()` returns the address its own code uses."""
    import subprocess

    source = directory / "runtime.cpp"
    source.write_text('namespace deep_gemm { inline int jit = 0; }\n'
                      'extern "C" int* runtime_address() { return &deep_gemm::jit; }\n')
    (directory / "exports.map").write_text("{ global: runtime_address; local: *; };\n")
    library = directory / "_C.so"
    subprocess.run(["g++", "-std=c++17", "-O1", "-fPIC", "-shared", *flags, str(source), "-o", str(library)],
                   check=True, cwd=directory)
    return library


def _runtime_addresses(first, second, mode):
    """runtime_address() of two libraries loaded in this order with dlopen `mode`, each in a fresh interpreter."""
    import subprocess
    import sys

    script = ("import ctypes, sys\n"
              "for path in sys.argv[2:]:\n"
              "    f = ctypes.CDLL(path, mode=int(sys.argv[1])).runtime_address\n"
              "    f.restype = ctypes.c_void_p\n"
              "    print(f())\n")
    result = subprocess.run([sys.executable, "-c", script, str(mode), str(first), str(second)],
                            capture_output=True, text=True, check=True)
    return [int(line) for line in result.stdout.split()]


@pytest.mark.parametrize("build,flags", [
    ("default", []),
    ("no_unique_symbolic", ["-fno-gnu-unique", "-Wl,-Bsymbolic"]),
    ("isolated", ["-fno-gnu-unique", "-Wl,-Bsymbolic", "-Wl,--version-script=exports.map"]),
])
def test_two_deepgemm_builds_share_one_runtime_unless_isolated(monkeypatch, tmp_path, build, flags):
    """A fork build and an upstream build (GCC defaults) of one inline variable, loaded in both orders, RTLD_LOCAL
    and RTLD_GLOBAL, each pair in a fresh process. GCC's default makes the variable GNU_UNIQUE and every pair shares
    one copy (the planted failure); -fno-gnu-unique -Wl,-Bsymbolic still shares it when the fork is loaded first and
    RTLD_GLOBAL; adding a version script that keeps the fork's symbols local separates every pair. The fork guard
    reads the same symbol tables and allows exactly the build that never shares."""
    import shutil

    from resin_models_cuda.deepseek_v41.sm90 import sgl_block32_gemm

    if shutil.which("g++") is None:
        pytest.skip("no g++ to build the test libraries")
    (tmp_path / "fork" / "deep_gemm").mkdir(parents=True)
    (tmp_path / "upstream" / "deep_gemm").mkdir(parents=True)
    fork = _deep_gemm_like_library(tmp_path / "fork" / "deep_gemm", flags)
    upstream = _deep_gemm_like_library(tmp_path / "upstream" / "deep_gemm", [])
    shared = {}
    for mode_name in ("RTLD_LOCAL", "RTLD_GLOBAL"):
        mode = getattr(os, mode_name)
        upstream_first = _runtime_addresses(upstream, fork, mode)
        fork_first = _runtime_addresses(fork, upstream, mode)
        shared[f"upstream_first_{mode_name}"] = upstream_first[0] == upstream_first[1]
        shared[f"fork_first_{mode_name}"] = fork_first[0] == fork_first[1]

    monkeypatch.setenv("ARC_SGL_DEEP_GEMM_PATH", str(tmp_path / "fork"))
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *args: SimpleNamespace(
        submodule_search_locations=[str(upstream.parent)]) if name == "deep_gemm" else real_find_spec(name, *args))
    reason = sgl_block32_gemm.shared_state_with_upstream()
    expected_shared = {
        "default": dict.fromkeys(shared, True),
        "no_unique_symbolic": {**dict.fromkeys(shared, False), "fork_first_RTLD_GLOBAL": True},
        "isolated": dict.fromkeys(shared, False),
    }[build]
    assert shared == expected_shared
    assert (reason is None) == (not any(shared.values()))
    assert build != "default" or "1 of them GNU_UNIQUE" in reason
    monkeypatch.setenv("ARC_SGL_DEEP_GEMM_PATH", str(tmp_path / "absent"))
    assert sgl_block32_gemm.shared_state_with_upstream() is None
