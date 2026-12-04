"""A prefix-storage provider's exception reaches the Engine's caller, and its pages do not leak.

A provider reports an expected miss with False. An exception, raised by lookup(), load() or store() or through the
future it returns, is a failure: the Engine releases the operation's pages, reschedules a request waiting on it without
the restore, logs and counts every failure, and then, under prefix_cache_storage_errors="raise" (the Engine default),
raises the first failure of a poll as the provider's own exception from the next step() or next_phase(); close()
completes shutdown first, then raises a failure no step has reported. The Engine stays usable. Under "disable" the
tier is detached and nothing is raised; HttpServer serves an engine whose mode is unset with "disable". A BaseException that is not an Exception is raised in
either mode. Under DistributedEngine a raised failure reaches every rank through the step vote, as any rank-local step
failure does.

These tests guard against a swallowed store failure: the request finishing without the error, has_work() staying true,
and close() raising an unrelated "cache page already has an incompatible access lease".
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import Future
from datetime import timedelta
from contextlib import closing
from pathlib import Path
from time import sleep
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from output_helpers import forward_output
from test_engine_overlap import AsyncRunner
from test_flat_cache import RecordingCachedRunner
from test_http_lifecycle import post, request_body, running_server

from resin import CacheGroupLayout, CacheLayout, Engine, Parallelism, RunnerConfig, SamplingParams, recipe
from resin.backend.distributed import DistributedEngine, DistributedWorker
from resin.backend.topology import ParallelGroups, ParallelismCapabilities
from resin.cache_storage import MemoryCacheStorage

CAPACITY = 32
STEPS = 200
MESSAGE = "storage backend down"
PROMPT = [1, 2, 3, 4, 5]


class RaisingStorage:
    """Lookups work (nothing stored yet, so they miss); every store() raises before returning a future."""

    def __init__(self):
        self.inner = MemoryCacheStorage(max_bytes=4096)
        self.store_calls = 0

    def lookup(self, keys):
        return self.inner.lookup(keys)

    def load(self, keys, buffers):
        return self.inner.load(keys, buffers)

    def store(self, keys, buffers):
        self.store_calls += 1
        raise RuntimeError(MESSAGE)

    def close(self):
        self.inner.close()


def _arena_export(arena):
    def buffers(groups, *, prefix_length):
        return tuple({"value": arena[slab : slab + 1]} for _, rows in groups for slab, _ in rows)

    return buffers


def _outcome(engine, request):
    """What the caller sees within STEPS engine steps: the error raised on the way, or the request's result and
    whether the engine went idle."""
    try:
        for _ in range(STEPS):
            if not engine.has_work():
                break
            engine.step()
    except Exception as error:  # noqa: BLE001 - which error surfaces is the outcome under test
        return f"failed: {type(error).__name__}: {error}"
    if not request.done:
        return f"stalled: request still running after {STEPS} steps, no error surfaced"
    busy = f", engine still busy after {STEPS} steps" if engine.has_work() else ""
    return f"finished {request.take_result()} without an error{busy}"


def test_engine_raises_when_storage_store_raises():
    runner = RecordingCachedRunner(CacheLayout(parent_capacity=CAPACITY, groups=[CacheGroupLayout(2)]))
    runner.cache_storage_buffers = _arena_export(torch.zeros(CAPACITY + 1, dtype=torch.uint8))
    store = RaisingStorage()
    engine = Engine(runner, prefix_cache=True, prefix_cache_storage=store, prefix_cache_storage_policy="write_through",
                    prefix_cache_max_inflight=2)
    request = engine.submit(PROMPT, sampling_params=SamplingParams(max_output_tokens=1))
    outcome = _outcome(engine, request)
    later = _drive(engine)  # the Engine keeps serving after reporting the failure
    try:
        engine.close()
    except Exception as error:  # noqa: BLE001 - recorded: a failed store must not surface only at close
        outcome += f"; close raised {type(error).__name__}: {error}"
    store.close()
    print(f"outcome: {outcome}; store calls {store.store_calls}")
    assert store.store_calls > 0
    assert outcome == f"failed: RuntimeError: {MESSAGE}" and later == [], outcome
    assert request.take_result() == [6]


class _Runner:
    runner_config = RunnerConfig(
        continuation_prefill=True,
        cache_layout=CacheLayout(parent_capacity=CAPACITY, groups=[CacheGroupLayout(2)]),
    )
    parallelism_capabilities = ParallelismCapabilities(attn_dp=True, expert_tp=True)

    def __init__(self):
        self.cache_storage_buffers = _arena_export(torch.zeros(CAPACITY + 1, dtype=torch.uint8))

    def bind_resources(self, binding):
        pass

    def release(self, ids):
        pass

    def forward_distributed(self, plan, context, *, prepared=None):
        if plan is None:
            return None
        return forward_output([int(plan.token_ids[int(end) - 1]) + 1 for end in plan.token_indptr[1:]])


def _rank(rank, rendezvous, output, failing, store_failure="raise", errors="raise"):
    """One attention-DP driver: failing ranks use a storage whose first store fails (`store_failure`: "raise" at
    submission or "late", through a future that reports itself finished only from its second check)."""
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    groups = ParallelGroups.create(Parallelism(world_size=2, attn_dp=2), distributed=dist, device_backend="gloo")
    if rank not in failing:
        store = MemoryCacheStorage(max_bytes=4096)
    elif store_failure == "raise":
        store = RaisingStorage()
    else:
        store = FailingStorage("store", store_failure)
    engine = DistributedEngine(DistributedWorker(_Runner(), groups), prefix_cache=True, prefix_cache_storage=store,
                               prefix_cache_storage_policy="write_through", prefix_cache_max_inflight=2,
                               prefix_cache_storage_errors=errors)
    request = engine.submit(PROMPT, sampling_params=SamplingParams(max_output_tokens=1))
    steps, outcome = 0, None
    try:
        while engine.has_work() and steps < STEPS:
            engine.step()
            steps += 1
    except Exception as error:  # noqa: BLE001 - which error surfaces is the outcome under test
        outcome = f"failed after {steps} steps: {type(error).__name__}: {error}"
    if outcome is None:
        outcome = f"finished {request.take_result()} without an error"
    failures = engine.local.metrics_snapshot().cache["prefix"]["storage_failures"]
    try:
        engine.close()
    except Exception as error:  # noqa: BLE001
        outcome += f"; close raised {type(error).__name__}: {error}"
    Path(output, f"rank{rank}.txt").write_text(f"{outcome}; storage failures {failures}")
    store.close()


def _spawn(tmp_path, *args):
    mp.start_processes(_rank, args=(str(tmp_path / "rendezvous"), str(tmp_path), *args), nprocs=2,
                       start_method="spawn", join=True)
    return [(tmp_path / f"rank{rank}.txt").read_text() for rank in range(2)]


@pytest.mark.parametrize("failing", [(0, 1), (1,)])
def test_distributed_engine_raises_on_every_rank_when_storage_store_raises(tmp_path, failing):
    """Every rank, including one whose own storage is healthy, reports the failing ranks' error (the distributed
    failure report names every rank that raised it, distributed._failure_report); close() then repeats that failure
    (a coordinated failure is fatal) rather than a page-lease error."""
    ranks = f"rank {failing[0]}" if len(failing) == 1 else f"ranks {', '.join(map(str, failing))}"
    for rank, outcome in enumerate(_spawn(tmp_path, failing)):
        print(f"rank {rank} outcome: {outcome}")
        expected = f"DistributedExecutionError: {ranks}: RuntimeError: {MESSAGE}"
        assert outcome.startswith("failed after") and expected in outcome, outcome
        assert "access lease" not in outcome, outcome


def test_distributed_failure_found_by_the_local_step_reaches_every_rank(tmp_path):
    """The failing store's future reports itself finished only after next_phase() polled, so the local step() is
    where the failure surfaces: right after the step that submitted it, on every rank."""
    for rank, outcome in enumerate(_spawn(tmp_path, (1,), "late")):
        print(f"rank {rank} outcome: {outcome}")
        assert outcome.startswith("failed after 1 steps: DistributedExecutionError: rank "), outcome
        assert f"rank 1: StorageDown: {MESSAGE}" in outcome and "access lease" not in outcome, outcome


def test_distributed_disable_keeps_every_rank_serving(tmp_path):
    outcomes = _spawn(tmp_path, (1,), "raise", "disable")
    print(outcomes)
    assert outcomes == ["finished [6] without an error; storage failures 0",
                        "finished [6] without an error; storage failures 1"]


class StorageDown(RuntimeError):
    pass


class LateFailure(Future):
    """A failed future that reports itself finished only from its second done() check."""

    def __init__(self, error):
        super().__init__()
        self.set_exception(error)
        self.checks = 0

    def done(self):
        self.checks += 1
        return self.checks > 1 and super().done()


class FailingStorage:
    """MemoryCacheStorage whose first `times` calls of one operation fail with `error`: raised at submission
    (`when="submit"`), through a finished future (`"future"`) or a future seen finished only on its second check
    (`"late"`). With `operation=None` nothing fails."""

    def __init__(self, operation=None, when="submit", *, error=StorageDown, times=1):
        self.inner = MemoryCacheStorage(max_bytes=4096)
        self.operation, self.when, self.error_type, self.times = operation, when, error, times
        self.errors = []
        self.calls = {"lookup": 0, "load": 0, "store": 0}

    @property
    def error(self):
        return self.errors[0]

    def _call(self, operation, *args):
        self.calls[operation] += 1
        if operation != self.operation or len(self.errors) == self.times:
            return getattr(self.inner, operation)(*args)
        self.errors.append(self.error_type(MESSAGE))
        if self.when == "submit":
            raise self.errors[-1]
        if self.when == "late":
            return LateFailure(self.errors[-1])
        future = Future()
        future.set_exception(self.errors[-1])
        return future

    def lookup(self, keys):
        return self._call("lookup", keys)

    def load(self, keys, buffers):
        return self._call("load", keys, buffers)

    def store(self, keys, buffers):
        return self._call("store", keys, buffers)

    def close(self):
        self.inner.close()


class PartialStorage(MemoryCacheStorage):
    """Keeps only part of every stored object (its last region is dropped). Lookups still find the keys; the load
    sees the missing region and reports False."""

    def __init__(self):
        super().__init__(max_bytes=4096)
        self.loads = []

    def store(self, keys, buffers):
        return super().store(keys, tuple(dict(list(regions.items())[:-1]) for regions in buffers))

    def load(self, keys, buffers):
        self.loads.append(super().load(keys, buffers))
        return self.loads[-1]


class ShortLookupStorage(MemoryCacheStorage):
    """Answers each lookup with one presence flag fewer than the keys it was asked about."""

    def lookup(self, keys):
        return super().lookup(keys[:-1])


def _engine(store, **options):
    runner = RecordingCachedRunner(CacheLayout(parent_capacity=CAPACITY, groups=[CacheGroupLayout(2)]))
    runner.cache_storage_buffers = _arena_export(torch.zeros(CAPACITY + 1, dtype=torch.uint8))
    options = dict(prefix_cache_storage_policy="write_through", prefix_cache_max_inflight=2) | options
    return Engine(runner, prefix_cache=True, prefix_cache_storage=store, **options)


def _drive(engine):
    """Step until idle; return what the steps raised."""
    raised = []
    for _ in range(1000):
        if not engine.has_work():
            return raised
        try:
            engine.step()
        except BaseException as error:  # noqa: BLE001 - which errors surface is the outcome under test
            raised.append(error)
        sleep(0.001)
    raise AssertionError(f"engine still busy after 1000 steps; raised {raised}")


def _twice(engine):
    """The same prompt twice, the second time with the device prefix cache cleared so only storage can restore it."""
    params = SamplingParams(max_output_tokens=1)
    first = engine.submit(PROMPT, sampling_params=params)
    raised = _drive(engine)
    engine.clear_prefix_cache()
    second = engine.submit(PROMPT, sampling_params=params)
    raised += _drive(engine)
    assert (first.take_result(), second.take_result()) == ([6], [6])
    return raised, second.cached_tokens


def _failures(engine):
    return engine.metrics_snapshot().cache["prefix"]["storage_failures"]


def _logged(caplog):
    return [record for record in caplog.records if record.name == "resin.cache_storage"]


@pytest.mark.parametrize(
    ("operation", "cached"),
    [
        (None, 4),      # control: the second request restores the first one's checkpoint from storage
        ("lookup", 4),  # the first request's lookup fails; its checkpoint is still stored and restored
        ("load", 0),    # the restore fails; the request falls back to prefill
        ("store", 0),   # nothing is stored, so the second request misses
    ],
)
@pytest.mark.parametrize("when", ["submit", "future"])
def test_storage_failure_is_raised_once_and_releases_its_pages(operation, cached, when, caplog):
    store = FailingStorage(operation, when)
    engine = _engine(store)
    assert engine.prefix_cache_storage_errors is None  # unset: raises
    raised, restored = _twice(engine)
    assert raised == store.errors, raised  # the provider's own exception, once
    assert restored == cached
    assert _failures(engine) == len(store.errors) == len(_logged(caplog))
    assert not engine.poisoned and not engine.has_work()
    engine.clear_prefix_cache()
    assert engine.cache_free_parent_count == CAPACITY  # no transfer still holds a page
    engine.close()
    store.close()


def test_failures_in_one_poll_are_all_logged_and_counted_and_the_first_is_raised(caplog):
    store = FailingStorage("lookup", "future", times=2)
    engine = _engine(store)
    params = SamplingParams(max_output_tokens=1)
    requests = [engine.submit(prompt, sampling_params=params) for prompt in (PROMPT, [7, 8, 9, 10, 11])]
    with pytest.raises(StorageDown) as caught:
        engine.step()  # both lookups finished before this poll
    assert caught.value is store.errors[0] and len(store.errors) == 2
    assert _drive(engine) == []  # the second failure is not raised later
    assert [request.take_result() for request in requests] == [[6], [12]]
    assert _failures(engine) == 2
    assert [record.exc_info[1] for record in _logged(caplog)] == store.errors
    assert all(record.levelno == logging.ERROR for record in _logged(caplog))
    engine.close()
    store.close()


def test_default_selective_policy_raises_a_failed_backup():
    """write_through_selective stores a checkpoint when a second request reuses it from the device cache."""
    store = FailingStorage("store")
    engine = _engine(store, prefix_cache_storage_policy="write_through_selective")
    params = SamplingParams(max_output_tokens=1)
    first = engine.submit(PROMPT, sampling_params=params)
    assert _drive(engine) == [] and store.calls["store"] == 0
    second = engine.submit(PROMPT, sampling_params=params)
    assert _drive(engine) == store.errors and store.calls["store"] == 1
    assert (first.take_result(), second.take_result(), second.cached_tokens) == ([6], [6], 4)
    engine.close()
    store.close()


class _OverlapRunner(AsyncRunner):
    runner_config = RunnerConfig(
        cache_layout=AsyncRunner.runner_config.cache_layout, max_accepted_per_step=3, continuation_prefill=True)

    def __init__(self):
        super().__init__()
        self.cache_storage_buffers = _arena_export(torch.zeros(17, dtype=torch.uint8))


def _overlap_run(store):
    runner = _OverlapRunner()
    engine = Engine(runner, prefix_cache=True, prefix_cache_storage=store, prefix_cache_storage_policy="write_through")
    decoding = engine.submit([1, 2, 3], sampling_params=SamplingParams(max_output_tokens=12))
    while not engine.overlap_pending:
        engine.step()
    # A long prompt is looked up in storage; its lookup is the operation that fails.
    looked_up = engine.submit(list(range(200)), sampling_params=SamplingParams(max_output_tokens=1))
    raised, pending = [], []
    for _ in range(STEPS):
        if not engine.has_work():
            break
        pending.append(engine.overlap_pending)
        try:
            engine.step()
        except StorageDown as error:
            raised.append((error, pending[-1]))
    results = decoding.take_result(), looked_up.take_result()
    poisoned = engine.poisoned
    engine.close()
    runner.shutdown()
    return raised, results, poisoned


def test_failure_arriving_while_an_overlapped_batch_is_pending():
    healthy = MemoryCacheStorage(max_bytes=4096)
    expected = _overlap_run(healthy)[1]
    healthy.close()
    store = FailingStorage("lookup")
    raised, results, poisoned = _overlap_run(store)
    assert raised == [(store.error, True)]  # raised while the decode batch was still enqueued
    assert results == expected and not poisoned
    store.close()


def test_close_reports_a_storage_failure_no_step_has_seen():
    store = FailingStorage("store")
    engine = _engine(store)
    engine.submit(PROMPT, sampling_params=SamplingParams(max_output_tokens=1))
    for _ in range(STEPS):
        engine.step()
        if store.calls["store"]:
            break
    assert store.calls["store"] == 1 and engine.has_work()  # submitted, failed, not yet reported
    with pytest.raises(StorageDown) as caught:
        engine.close()
    assert caught.value is store.error and engine.closed and not engine.poisoned
    assert engine.cache_free_parent_count == CAPACITY
    engine.close()
    store.close()


@pytest.mark.parametrize("operation", ["lookup", "load", "store"])
def test_disable_detaches_the_tier_and_keeps_serving(operation, caplog):
    store = FailingStorage(operation)
    engine = _engine(store, prefix_cache_storage_errors="disable")
    assert engine.prefix_cache_storage_errors == "disable"
    raised, restored = _twice(engine)
    calls = dict(store.calls)
    third = engine.submit(PROMPT, sampling_params=SamplingParams(max_output_tokens=1))
    raised += _drive(engine)
    assert raised == [] and third.take_result() == [6]
    assert store.calls == calls  # detached: nothing reaches the provider after the failure
    assert _failures(engine) == 1 and [record.exc_info[1] for record in _logged(caplog)] == store.errors
    assert not engine.poisoned
    engine.close()
    store.close()


@pytest.mark.parametrize("errors", ["raise", "disable"])
@pytest.mark.parametrize(("operation", "when"), [("lookup", "submit"), ("store", "future")])
def test_an_interrupt_is_always_raised_and_releases_what_it_can(operation, when, errors):
    """An interrupted lookup misses; a future that finished with an interrupt has released its buffers."""
    store = FailingStorage(operation, when, error=KeyboardInterrupt)
    engine = _engine(store, prefix_cache_storage_errors=errors)
    request = engine.submit(PROMPT, sampling_params=SamplingParams(max_output_tokens=1))
    raised = _drive(engine)
    assert raised == store.errors and isinstance(raised[0], KeyboardInterrupt)
    assert request.take_result() == [6] and not engine.poisoned and not engine.has_work()
    engine.clear_prefix_cache()
    assert engine.cache_free_parent_count == CAPACITY
    engine.close()
    store.close()


class _InterruptedWait(Future):
    """A store that never finishes; waiting on it is interrupted."""

    def result(self, timeout=None):
        raise KeyboardInterrupt


def test_an_interrupted_wait_keeps_the_transfer_pages_and_raises():
    store = MemoryCacheStorage(max_bytes=4096)
    store.store = lambda keys, buffers: _InterruptedWait()
    engine = _engine(store)
    request = engine.submit(PROMPT, sampling_params=SamplingParams(max_output_tokens=1))
    for _ in range(STEPS):
        if request.done:
            break
        engine.step()
    with pytest.raises(KeyboardInterrupt):
        engine.close()  # close waits on the store; the transfer's buffer access stays unknown
    assert engine.poisoned and not engine.closed
    store.close()


def test_partial_storage_data_falls_back_to_prefill():
    store = PartialStorage()
    engine = _engine(store)
    raised, restored = _twice(engine)
    assert raised == [] and restored == 0
    assert [load.result() for load in store.loads] == [False]  # the restore was attempted and refused
    assert not engine.has_work()
    engine.close()
    store.close()


def test_malformed_lookup_result_is_raised():
    store = ShortLookupStorage(max_bytes=4096)
    engine = _engine(store)
    request = engine.submit(PROMPT, sampling_params=SamplingParams(max_output_tokens=1))
    raised = _drive(engine)
    assert [type(error) for error in raised] == [ValueError], raised
    assert request.take_result() == [6] and request.cached_tokens == 0
    engine.close()
    store.close()


def _served(store):
    runner = RecordingCachedRunner(CacheLayout(parent_capacity=CAPACITY, groups=[CacheGroupLayout(2)]))
    runner.cache_storage_buffers = _arena_export(torch.zeros(CAPACITY + 1, dtype=torch.uint8))
    return runner, dict(prefix_cache=True, prefix_cache_storage=store, prefix_cache_storage_policy="write_through")


@pytest.mark.parametrize(("errors", "served"), [(None, "disable"), ("raise", "raise"), ("disable", "disable")])
def test_http_server_disables_an_unset_mode_and_keeps_an_explicit_one(errors, served):
    with closing(MemoryCacheStorage(max_bytes=4096)) as store:
        runner, options = _served(store)
        if errors is not None:
            options["prefix_cache_storage_errors"] = errors
        with running_server(runner, _prompt_recipe(), engine_options=options) as (_, engine, _, errors_, _, _):
            assert engine.prefix_cache_storage_errors == served and errors_ == []


def test_http_server_keeps_serving_through_a_failing_tier_by_default():
    store = FailingStorage("store")
    runner, options = _served(store)
    with running_server(runner, _prompt_recipe(), engine_options=options) as (_, engine, _, errors, base, _):
        assert engine.prefix_cache_storage_errors == "disable"
        for _ in range(2):
            with post(base, request_body(max_tokens=1)) as response:
                assert response.status == 200 and json.load(response)["choices"]
        assert errors == [] and len(store.errors) == 1
    store.close()


def _prompt_recipe():
    return SimpleNamespace(
        tokenizer=None, stop_token_ids=[], render=lambda *args, **kwargs: recipe.RenderedPrompt(PROMPT),
        create_parser=lambda prompt: SimpleNamespace(feed=lambda ids: []))


class HeldLookupStorage(MemoryCacheStorage):
    """Once armed, the first lookup is answered only by release() and the second fails."""

    def __init__(self):
        super().__init__(max_bytes=4096)
        self.armed, self.lookups, self.loads = False, 0, 0
        self.held, self.error = Future(), StorageDown(MESSAGE)

    def lookup(self, keys):
        if not self.armed:
            return super().lookup(keys)
        self.lookups += 1
        if self.lookups == 1:
            self.held_keys = keys
            return self.held
        future = Future()
        future.set_exception(self.error)
        return future

    def release(self):
        self.held.set_result(super().lookup(self.held_keys).result())

    def load(self, keys, buffers):
        self.loads += self.armed
        return super().load(keys, buffers)


def test_disable_detaches_while_other_operations_are_in_flight(caplog):
    store = HeldLookupStorage()
    fill = _engine(store)
    fill.submit(PROMPT, sampling_params=SamplingParams(max_output_tokens=1))
    assert _drive(fill) == []  # stores the prompt's checkpoint
    fill.close()
    store.armed = True
    engine = _engine(store, prefix_cache_storage_errors="disable")
    params = SamplingParams(max_output_tokens=1)
    waiting = engine.submit(PROMPT, sampling_params=params)  # its lookup is held: a host hit once answered
    other = engine.submit([7, 8, 9, 10, 11], sampling_params=params)  # its lookup fails: the tier detaches
    for _ in range(STEPS):
        engine.step()
        if other.done:
            break
    assert other.take_result() == [12] and not waiting.done and engine.has_work()  # the held lookup keeps draining
    store.release()
    assert _drive(engine) == []
    # A lookup that finishes after the tier detached is a miss: nothing is loaded.
    assert waiting.take_result() == [6] and waiting.cached_tokens == 0 and store.loads == 0
    assert store.lookups == 2 and _failures(engine) == 1 and len(_logged(caplog)) == 1
    engine.clear_prefix_cache()
    assert engine.cache_free_parent_count == CAPACITY
    engine.close()
    store.close()
