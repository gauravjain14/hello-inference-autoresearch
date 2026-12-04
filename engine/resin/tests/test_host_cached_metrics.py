"""Cached input tokens are reported by where the prefix was found: resident device pages or prefix storage (host)."""

from __future__ import annotations

import json
import time
import urllib.request
from contextlib import closing
from types import SimpleNamespace

import torch
from test_flat_cache import RecordingCachedRunner
from test_http_lifecycle import post, request_body, running_server

from resin import CacheGroupLayout, CacheLayout, Engine, SamplingParams, recipe
from resin.cache_storage import MemoryCacheStorage

PROMPT = [1, 2, 3, 4, 5]


def _runner():
    runner = RecordingCachedRunner(CacheLayout(parent_capacity=32, groups=[CacheGroupLayout(2)]))
    arena = torch.zeros(33, dtype=torch.uint8)
    runner.cache_storage_buffers = lambda groups, *, prefix_length: tuple(
        {"value": arena[slab : slab + 1]} for _, rows in groups for slab, _ in rows)
    return runner


def _options(store=None):
    options = {"prefix_cache": True}
    if store is not None:
        options.update(prefix_cache_storage=store, prefix_cache_storage_policy="write_through")
    return options


def _complete(engine):
    request = engine.submit(PROMPT, sampling_params=SamplingParams(max_output_tokens=1))
    for _ in range(10_000):
        if request.done:
            assert request.take_result() == [6]
            return request.cached_tokens
        engine.step()
        time.sleep(0.0005)
    raise AssertionError("request did not finish")


def _fill(store):
    """A first engine stores the prompt's prefix; closing it retires the write."""
    with Engine(_runner(), **_options(store)) as engine:
        assert _complete(engine) == 0


def _requests(engine):
    snapshot = engine.metrics_snapshot().requests
    return snapshot["cached_tokens"], snapshot["host_cached_tokens"]


def test_snapshot_counts_host_restored_tokens_separately():
    with closing(MemoryCacheStorage(max_bytes=4096)) as store:
        _fill(store)
        with Engine(_runner(), **_options(store)) as engine:  # no resident pages: the prefix comes from host
            assert _complete(engine) == 4
            assert _requests(engine) == (4, 4)


def test_device_hits_alone_report_zero_host_tokens():
    with Engine(_runner(), **_options()) as engine:
        assert [_complete(engine) for _ in range(2)] == [0, 4]
        assert _requests(engine) == (4, 0)


def _recipe():
    return SimpleNamespace(
        tokenizer=None,
        stop_token_ids=[],
        render=lambda *args, **kwargs: recipe.RenderedPrompt(PROMPT),
        create_parser=lambda prompt: SimpleNamespace(feed=lambda ids: []),
    )


class ServerError(Exception):
    """A server-side error during a test (raised outside AssertionError so an xfail(raises=AssertionError) cannot
    swallow it)."""


def _serve(store, posts, expect):
    """POST the prompt `posts` times to a fresh server. Returns the cached tokens each response reported and the
    cached_tokens_total series by cache_source, polled until they equal `expect` (publication lags the response)."""
    with running_server(_runner(), _recipe(), engine_options=_options(store)) as (_, _, _, errors, base, _):
        cached = []
        for _ in range(posts):
            with post(base, request_body(max_tokens=1)) as response:
                cached.append(json.load(response)["usage"]["prompt_tokens_details"]["cached_tokens"])
        deadline, seen = time.monotonic() + 5, {}
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{base}/metrics", timeout=2) as response:
                lines = response.read().decode().splitlines()
            seen = {line.split('cache_source="', 1)[1].split('"', 1)[0]: float(line.rsplit(" ", 1)[1])
                    for line in lines if line.startswith("resin:cached_tokens_total{")}
            if seen == expect:
                break
            time.sleep(0.05)
        if errors:
            raise ServerError(errors)
        return cached, seen


def test_http_metrics_label_device_hits_as_device():
    cached, seen = _serve(None, posts=2, expect={"device": 4.0, "host": 0.0})
    assert cached == [0, 4]
    assert seen == {"device": 4.0, "host": 0.0}


def _filled_store():
    store = MemoryCacheStorage(max_bytes=4096)
    _serve(store, posts=1, expect={"device": 0.0, "host": 0.0})  # computes and writes the prefix through to host
    assert len(store.objects) > 0
    return store


def test_http_metrics_label_host_restores_as_host():
    """A new server (nothing resident) restores the prefix from host; the engine counts it under cache_source="host"."""
    with closing(_filled_store()) as store:
        _, seen = _serve(store, posts=1, expect={"device": 0.0, "host": 4.0})
    assert seen == {"device": 0.0, "host": 4.0}


def test_http_usage_reports_host_restored_tokens():
    with closing(_filled_store()) as store:
        cached, _ = _serve(store, posts=1, expect={"device": 0.0, "host": 4.0})
    assert cached == [4]
