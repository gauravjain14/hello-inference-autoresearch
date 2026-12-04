"""A prefix restored from host storage is reusable on the device afterwards (directly and over HTTP).

A restored checkpoint is published to the device prefix cache like a computed one, without offering storage the objects
it was just loaded from, so a repeat is a device hit rather than another host-to-device copy. Over HTTP the usage
field reports cached tokens at completion, after a restore has resolved. Layouts with recurrent state do not publish a
restored checkpoint yet (xfail below).

These tests guard against restored tokens never being published (a fresh engine whose store holds the 4-token prefix
of a 5-token prompt served three identical requests as cached [4, 4, 4], host_cached_tokens 12 of 12) and against the
HTTP usage field reading cached_tokens at submission, before the restore (0 for every restore).
"""

from __future__ import annotations

import time
import urllib.request
from contextlib import closing
from types import SimpleNamespace

import pytest
import torch
from test_flat_cache import RecordingCachedRunner, _window_layout
from test_http_lifecycle import post, request_body, running_server

from resin import CacheGroupFamily, CacheGroupLayout, CacheLayout, Engine, SamplingParams, recipe
from resin.cache_storage import MemoryCacheStorage

PROMPT = [1, 2, 3, 4, 5]
OPTIONS = dict(prefix_cache=True, prefix_cache_storage_policy="write_through")


def _runner():
    runner = RecordingCachedRunner(CacheLayout(parent_capacity=32, groups=[CacheGroupLayout(2)]))
    arena = torch.zeros(33, dtype=torch.uint8)
    runner.cache_storage_buffers = lambda groups, *, prefix_length: tuple(
        {"value": arena[slab : slab + 1]} for _, rows in groups for slab, _ in rows)
    return runner


def _complete(engine):
    request = engine.submit(PROMPT, sampling_params=SamplingParams(max_output_tokens=1))
    for _ in range(10_000):
        if request.done:
            assert request.take_result() == [6]
            return request.cached_tokens
        engine.step()
        time.sleep(0.0005)
    raise AssertionError("request did not finish")


def test_restored_prefix_is_reused_from_the_device():
    with closing(MemoryCacheStorage(max_bytes=4096)) as store:
        with Engine(_runner(), prefix_cache_storage=store, **OPTIONS) as engine:
            assert _complete(engine) == 0  # computes and writes the prefix through to host
        with Engine(_runner(), prefix_cache_storage=store, **OPTIONS) as engine:
            cached = [_complete(engine) for _ in range(3)]
            host = engine.metrics_snapshot().requests["host_cached_tokens"]
    assert cached == [4, 4, 4]
    assert host == 4, f"only the first request should come from host; host_cached_tokens {host} of {sum(cached)}"


def _host_device(base, expect):
    """cached_tokens_total by cache_source from /metrics, polled until it equals `expect` (publication lags)."""
    deadline, seen = time.monotonic() + 5, {}
    while time.monotonic() < deadline:
        with urllib.request.urlopen(f"{base}/metrics", timeout=2) as response:
            lines = response.read().decode().splitlines()
        seen = {line.split('cache_source="', 1)[1].split('"', 1)[0]: float(line.rsplit(" ", 1)[1])
                for line in lines if line.startswith("resin:cached_tokens_total{")}
        if seen == expect:
            break
        time.sleep(0.05)
    return seen


def test_http_repeat_after_a_host_restore_hits_the_device():
    """Engine counters as ground truth (the HTTP usage field reads cached_tokens at submission, before a restore
    completes, so it reports 0 for restores). Expected: request 1 restores 4 tokens from host, request 2 finds them
    on the device."""
    prompt_recipe = SimpleNamespace(
        tokenizer=None, stop_token_ids=[], render=lambda *args, **kwargs: recipe.RenderedPrompt(PROMPT),
        create_parser=lambda prompt: SimpleNamespace(feed=lambda ids: []))
    with closing(MemoryCacheStorage(max_bytes=4096)) as store:
        options = dict(prefix_cache_storage=store, **OPTIONS)
        with running_server(_runner(), prompt_recipe, engine_options=options) as (_, _, _, errors, base, _):
            with post(base, request_body(max_tokens=1)) as response:
                response.read()
            _host_device(base, {"device": 0.0, "host": 0.0})
        if errors or not store.objects:
            raise RuntimeError(f"fill failed: errors {errors}, stored objects {len(store.objects)}")
        with running_server(_runner(), prompt_recipe, engine_options=options) as (_, _, _, errors, base, _):
            for _ in range(2):
                with post(base, request_body(max_tokens=1)) as response:
                    response.read()
            seen = _host_device(base, {"device": 4.0, "host": 4.0})
        if errors:
            raise RuntimeError(f"server errors {errors}")
    assert seen == {"device": 4.0, "host": 4.0}, f"cached tokens by source {seen}"


class CountingStorage(MemoryCacheStorage):
    def __init__(self):
        super().__init__(max_bytes=4096)
        self.stores = 0

    def store(self, keys, buffers):
        self.stores += 1
        return super().store(keys, buffers)


def test_restored_prefix_is_not_offered_to_storage_again():
    with closing(CountingStorage()) as store:
        with Engine(_runner(), prefix_cache_storage=store, **OPTIONS) as engine:
            _complete(engine)
        filled = store.stores
        with Engine(_runner(), prefix_cache_storage=store, **OPTIONS) as engine:
            cached = [_complete(engine) for _ in range(3)]
    assert filled > 0 and cached == [4, 4, 4]
    assert store.stores == filled, f"{store.stores - filled} stores of data storage already held"


def test_restored_sliding_window_prefix_is_reused_from_the_device():
    """A sliding-window checkpoint is transient on the device until its request retires; retiring the restoring
    request retains it without storing it again."""

    def runner():
        windowed = RecordingCachedRunner(_window_layout())
        windowed.cache_storage_buffers = _runner().cache_storage_buffers
        return windowed

    with closing(CountingStorage()) as store:
        with Engine(runner(), prefix_cache_storage=store, **OPTIONS) as engine:
            assert _complete(engine) == 0
        filled = store.stores
        with Engine(runner(), prefix_cache_storage=store, **OPTIONS) as engine:
            cached = [_complete(engine) for _ in range(3)]
            host = engine.metrics_snapshot().requests["host_cached_tokens"]
    assert (cached, host) == ([4, 4, 4], 4)
    assert filled > 0 and store.stores == filled, f"{store.stores - filled} stores of data storage already held"


class RecurrentRunner(RecordingCachedRunner):
    """Reports every state checkpoint that ends at its row's last token."""

    def forward(self, plan):
        output = super().forward(plan)
        end = plan.context_lengths[0] + len(plan.token_ids)
        slots = plan.cache_groups[1].state.checkpoint_slots
        return output.with_state_checkpoints(
            tuple(reservation for reservation, _, prefix, _, _ in slots if prefix == end))


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="a restored checkpoint with recurrent state is not published to the device prefix cache "
                          "(PagedKvResources::publish refuses live state; it needs a state snapshot)")
def test_restored_recurrent_checkpoint_is_reused_from_the_device():
    def runner():
        groups = [CacheGroupLayout(2), CacheGroupLayout(2, family=CacheGroupFamily.STATE)]
        recurrent = RecurrentRunner(CacheLayout(parent_capacity=32, groups=groups))
        recurrent.cache_storage_buffers = _runner().cache_storage_buffers
        return recurrent

    options = dict(OPTIONS, state_tracking_interval=2, prefix_cache_checkpoint_interval=2)
    with closing(MemoryCacheStorage(max_bytes=8192)) as store:
        with Engine(runner(), prefix_cache_storage=store, **options) as engine:
            if _complete(engine) != 0:
                raise RuntimeError("the filling engine found a cached prefix")
        with Engine(runner(), prefix_cache_storage=store, **options) as engine:
            cached = [_complete(engine) for _ in range(3)]
            host = engine.metrics_snapshot().requests["host_cached_tokens"]
    assert cached == [4, 4, 4]
    assert host == 4, f"only the first request should come from host; host_cached_tokens {host} of {sum(cached)}"


# ---- a short device match does not hide a longer one in storage (lane-inkling-hosttier) ---------------------------------
LONG, SHORT = [1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 20]


def _cached(engine, prompt):
    request = engine.submit(prompt, sampling_params=SamplingParams(max_output_tokens=1))
    for _ in range(10_000):
        if request.done:
            assert request.take_result() == [prompt[-1] + 1]
            return request.cached_tokens
        engine.step()
        time.sleep(0.0005)
    raise AssertionError("request did not finish")


def _chunked(**options):
    from resin import SchedulerConfig
    return dict(scheduler_config=SchedulerConfig(prefill_chunk_size=2), **options)


def test_a_short_device_match_asks_storage_for_a_longer_one_first():
    """The device holds SHORT's 4-token checkpoint (a prefix of LONG); storage holds LONG's 8. LONG would leave 5 tokens
    (more than one 2-token prefill chunk) unread on the device's match, so storage is asked first: 8 from host."""
    with closing(MemoryCacheStorage(max_bytes=4096)) as store:
        with Engine(_runner(), prefix_cache_storage=store, **_chunked(**OPTIONS)) as engine:
            assert _cached(engine, LONG) == 0
        with Engine(_runner(), prefix_cache_storage=store, **_chunked(**OPTIONS)) as engine:
            _cached(engine, SHORT)
            assert _cached(engine, LONG) == 8
            assert engine.metrics_snapshot().requests["host_cached_tokens"] >= 8


def test_when_storage_has_nothing_longer_the_device_match_is_restored_and_counted():
    """Storage holds nothing longer than the device's 4 tokens (selective policy: SHORT's checkpoint is not stored before
    a reuse): the device match set aside is restored, and counted as cached."""
    with closing(MemoryCacheStorage(max_bytes=4096)) as store:
        options = _chunked(prefix_cache=True, prefix_cache_storage_policy="write_through_selective")
        with Engine(_runner(), prefix_cache_storage=store, **options) as engine:
            assert _cached(engine, SHORT) == 0
            assert _cached(engine, LONG) == 4
            snapshot = engine.metrics_snapshot().requests
    assert snapshot["host_cached_tokens"] == 0


def test_without_a_storage_tier_the_device_match_is_used_at_once():
    with Engine(_runner(), **_chunked(prefix_cache=True)) as engine:
        assert _cached(engine, SHORT) == 0
        assert _cached(engine, LONG) == 4
