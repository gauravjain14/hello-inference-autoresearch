"""Prefix storage under attention DP: each single-rank replica stores and restores its own cache pages through
DistributedWorker; replicated or sharded replicas refuse the export."""

from __future__ import annotations

from concurrent.futures import Future
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from output_helpers import forward_output

from resin import CacheGroupLayout, CacheLayout, Parallelism, RunnerConfig, SamplingParams
from resin.backend.distributed import DistributedEngine, DistributedExecutionError, DistributedWorker
from resin.backend.topology import ParallelGroups, ParallelismCapabilities
from resin.cache_storage import MemoryCacheStorage

CAPACITY = 32
PROMPT = [1, 2, 3, 4, 5]


class ArenaRunner:
    """Each slab's cache bytes are one uint8 in `arena`, distinct per slab and per rank; exports hand those bytes to
    the Engine's prefix storage."""

    runner_config = RunnerConfig(
        continuation_prefill=True,
        cache_layout=CacheLayout(parent_capacity=CAPACITY, groups=[CacheGroupLayout(2)]),
    )
    parallelism_capabilities = ParallelismCapabilities(attn_dp=True, attn_tp=True, expert_tp=True)

    def __init__(self, base):
        self.arena = (torch.arange(CAPACITY + 1) + base).to(torch.uint8)

    def bind_resources(self, binding):
        pass

    def release(self, ids):
        pass

    def cache_storage_buffers(self, groups, *, prefix_length):
        return tuple({"value": self.arena[slab : slab + 1]} for _, rows in groups for slab, _ in rows)

    def forward_distributed(self, plan, context, *, prepared=None):
        if plan is None:
            return None
        return forward_output([int(plan.token_ids[int(end) - 1]) + 1 for end in plan.token_indptr[1:]])


class RecordingStorage:
    """MemoryCacheStorage that records which slab each stored region came from and each loaded region went to. With
    `drop`, loads report success without copying: the hit count still says restored, only the bytes can tell."""

    def __init__(self, arena, *, drop=False):
        self.inner, self.arena, self.drop = MemoryCacheStorage(max_bytes=4096), arena, drop
        self.stored, self.loaded = {}, {}

    def _slabs(self, keys, buffers, into):
        # One object per key: named regions ("group/block/value"), each a one-byte view of a slab.
        for key, regions in zip(keys, buffers, strict=True):
            for name, region in regions.items():
                into[key, name] = region.data_ptr() - self.arena.data_ptr()

    def lookup(self, keys):
        return self.inner.lookup(keys)

    def store(self, keys, buffers):
        self._slabs(keys, buffers, self.stored)
        return self.inner.store(keys, buffers)

    def load(self, keys, buffers):
        self._slabs(keys, buffers, self.loaded)
        if not self.drop:
            return self.inner.load(keys, buffers)
        future = Future()
        future.set_result(True)
        return future

    def close(self):
        self.inner.close()


def _complete(engine, salt):
    request = engine.submit(PROMPT, sampling_params=SamplingParams(max_output_tokens=1), cache_salt=salt)
    steps = 0
    while engine.has_work():
        engine.step()
        steps += 1
        assert steps < 2000
    assert request.take_result() == [6]
    return request.cached_tokens


def _init(rank, rendezvous, topology):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    return ParallelGroups.create(topology, distributed=dist, device_backend="gloo")


def _rank(rank, rendezvous, mode, output):
    groups = _init(rank, rendezvous, Parallelism(world_size=2, attn_dp=2))
    runner = ArenaRunner(base=40 + 100 * rank)
    worker = DistributedWorker(runner, groups)
    store = None if mode == "none" else RecordingStorage(runner.arena, drop=mode == "dropping")
    options = dict(prefix_cache=True, max_running_requests=4)
    if store is not None:
        options.update(prefix_cache_storage=store, prefix_cache_storage_policy="write_through",
                       prefix_cache_max_inflight=2)
    engine = DistributedEngine(worker, **options)
    salt = f"rank-{rank}"
    first = _complete(engine, salt)
    original = runner.arena.clone()
    engine.local.clear_prefix_cache()   # drop the device checkpoint ...
    runner.arena.zero_()                # ... and its bytes: only host storage can bring them back
    second = _complete(engine, salt)
    loaded = store.loaded if store is not None else {}
    stored = store.stored if store is not None else {}
    # Every restored slab holds exactly the byte of the slab its key was stored from (this rank's own values).
    exact = bool(loaded) and all(
        region in stored and int(runner.arena[slab]) == int(original[stored[region]])
        for region, slab in loaded.items())
    engine.close()
    if store is not None:
        store.close()
    Path(output, f"rank{rank}.txt").write_text(f"{first} {second} {len(loaded)} {exact}")
    dist.destroy_process_group()


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("memory", "0 4 2 True"),     # stored on first use; both 2-token blocks restored, byte for byte
        ("dropping", "0 4 2 False"),  # negative control: hits reported, payload dropped; only the bytes catch it
        ("none", "0 0 0 False"),      # negative control: without storage the second request recomputes
    ],
)
def test_attention_dp_ranks_store_and_restore_their_own_pages(tmp_path, mode, expected):
    mp.start_processes(_rank, args=(str(tmp_path / "rendezvous"), mode, str(tmp_path)), nprocs=2,
                       start_method="spawn")
    for rank in range(2):
        assert (tmp_path / f"rank{rank}.txt").read_text() == expected


class _ExportRunner:
    runner_config = RunnerConfig()

    def __init__(self):
        self.calls = 0

    def cache_storage_buffers(self, groups, *, prefix_length):
        self.calls += 1
        return ()

    def forward(self, plan):
        raise AssertionError("export must not execute the model")


def _tp_rank(rank, rendezvous, output):
    groups = _init(rank, rendezvous, Parallelism(world_size=2, attn_tp=2))
    runner = _ExportRunner()
    worker = DistributedWorker(runner, groups)
    try:
        worker.cache_storage_buffers((), prefix_length=0)
        result = "exported"
    except NotImplementedError as error:
        result = f"refused: {error}; runner calls {runner.calls}"
    Path(output, f"rank{rank}.txt").write_text(result)
    dist.destroy_process_group()


def test_tensor_parallel_replicas_refuse_prefix_storage(tmp_path):
    mp.start_processes(_tp_rank, args=(str(tmp_path / "rendezvous"), str(tmp_path)), nprocs=2, start_method="spawn")
    for rank in range(2):
        assert (tmp_path / f"rank{rank}.txt").read_text() == (
            "refused: prefix storage requires single-rank attention replicas; runner calls 0")


def _tp_engine_rank(rank, rendezvous, output):
    groups = _init(rank, rendezvous, Parallelism(world_size=2, attn_tp=2))
    worker = DistributedWorker(ArenaRunner(base=40), groups)
    if groups.is_driver:
        store = MemoryCacheStorage(max_bytes=4096)
        try:
            DistributedEngine(worker, prefix_cache=True, prefix_cache_storage=store)
            result = "constructed"
        except DistributedExecutionError as error:
            result = f"refused: {error}"
        store.close()
    else:
        try:
            worker.serve()  # the driver's failed initialization closes the replica with its error
            result = "served"
        except DistributedExecutionError as error:
            result = f"refused: {error}"
    Path(output, f"rank{rank}.txt").write_text(result)
    dist.destroy_process_group()


def test_tensor_parallel_engine_refuses_prefix_storage(tmp_path):
    mp.start_processes(_tp_engine_rank, args=(str(tmp_path / "rendezvous"), str(tmp_path)), nprocs=2,
                       start_method="spawn")
    for rank in range(2):  # the driver's construction fails and the follower is closed with the same error
        # (failure reports may append the raising location, so compare the reported error, not the whole text)
        assert (tmp_path / f"rank{rank}.txt").read_text().startswith(
            "refused: rank 0: NotImplementedError: prefix storage requires single-rank attention replicas")


def _tp_replicated_host_tier_rank(rank, rendezvous, output):
    import os

    os.environ["RESIN_TP_HOST_TIER"] = "1"
    groups = _init(rank, rendezvous, Parallelism(world_size=2, attn_tp=2))
    runner = ArenaRunner(base=40)
    original = runner.arena.clone()
    worker = DistributedWorker(runner, groups)
    if groups.is_driver:
        store = RecordingStorage(runner.arena, drop=False)
        engine = DistributedEngine(
            worker,
            prefix_cache=True,
            prefix_cache_storage=store,
            prefix_cache_storage_policy="write_through",
            prefix_cache_max_inflight=2,
        )
        first = _complete(engine, "tp-shared")
        engine.local.clear_prefix_cache()
        runner.arena.zero_()
        second = _complete(engine, "tp-shared")
        loaded = dict(store.loaded)
        stored = dict(store.stored)
        exact = bool(loaded) and all(
            region in stored and int(runner.arena[slab]) == int(original[stored[region]])
            for region, slab in loaded.items()
        )
        # Share restored slab indices with follower so follower verifies its own bytes too
        slabs_info = [(int(slab), int(original[stored[region]])) for region, slab in loaded.items()]
        Path(output, "slabs.txt").write_text(" ".join(f"{s}:{v}" for s, v in slabs_info))
        engine.close()
        store.close()
        dist.barrier(group=groups.replica.handle)
        Path(output, f"rank{rank}.txt").write_text(f"{first} {second} {len(loaded)} {exact}")
    else:
        # Follower starts with an all-zero arena: ONLY coalesced cache_broadcast can restore its bytes!
        runner.arena.zero_()
        worker.serve()
        dist.barrier(group=groups.replica.handle)
        pairs = [tuple(int(x) for x in item.split(":")) for item in Path(output, "slabs.txt").read_text().split()]
        exact = bool(pairs) and all(int(runner.arena[s]) == v for s, v in pairs)
        Path(output, f"rank{rank}.txt").write_text(f"0 4 {len(pairs)} {exact}")
    dist.destroy_process_group()


def test_tensor_parallel_replicated_host_tier_broadcasts_bit_exact(tmp_path):
    """With RESIN_TP_HOST_TIER=1, TP driver stores to host DRAM and coalesced-broadcasts restored bytes to all followers."""
    mp.start_processes(
        _tp_replicated_host_tier_rank,
        args=(str(tmp_path / "rendezvous"), str(tmp_path)),
        nprocs=2,
        start_method="spawn",
    )
    for rank in range(2):
        assert (tmp_path / f"rank{rank}.txt").read_text() == "0 4 2 True"
