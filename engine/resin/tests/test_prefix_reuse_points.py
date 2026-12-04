"""Where a prefix can be reused (docs/inkling_prefix_reuse.md): a repeated prompt and two prompts sharing a long prefix,
on a full-context layout and on a layout with per-sequence state (Inkling's kind). The measure is the second request's
cached tokens after the first completes."""

from __future__ import annotations

import time

import pytest
from test_flat_cache import RecordingCachedRunner, _window_layout
from test_storage_reuse import RecurrentRunner

from resin import CacheGroupFamily, CacheGroupLayout, CacheLayout, Engine, SamplingParams, SchedulerConfig

SHARED = list(range(100, 120))  # 20 tokens: a system prompt both requests start with


def _layout(kind: str) -> CacheLayout:
    if kind == "window":
        return _window_layout(64)
    groups = [CacheGroupLayout(2)]
    if kind == "state":
        groups.append(CacheGroupLayout(2, family=CacheGroupFamily.STATE))
    return CacheLayout(parent_capacity=64, groups=groups)


def _second_cached(kind: str, first: list[int], second: list[int], chunk: int, outputs: int = 1,
                   checkpoint: int = 0) -> int:
    options = dict(prefix_cache=True, scheduler_config=SchedulerConfig(prefill_chunk_size=chunk))
    if checkpoint:
        options["prefix_cache_checkpoint_interval"] = checkpoint
    if kind == "state":
        options["state_tracking_interval"] = 2
    runner = RecurrentRunner(_layout(kind)) if kind == "state" else RecordingCachedRunner(_layout(kind))
    with Engine(runner, **options) as engine:
        cached = []
        for prompt in (first, second):
            request = engine.submit(prompt, sampling_params=SamplingParams(max_output_tokens=outputs))
            for _ in range(10_000):
                if request.done:
                    break
                engine.step()
                time.sleep(0.0002)
            assert request.done
            cached.append(request.cached_tokens)
    assert cached[0] == 0
    return cached[1]


CASES = {  # first prompt, second prompt, prefill chunk, reply tokens, checkpoint interval
    "repeat-9": (list(range(1, 10)), list(range(1, 10)), 64, 1, 0),
    "repeat-8": (list(range(1, 9)), list(range(1, 9)), 64, 1, 0),
    "shared-20-one-chunk": (SHARED + [1, 2, 3], SHARED + [7, 8, 9], 64, 1, 0),
    "shared-20-chunks-of-8": (SHARED + [1, 2, 3], SHARED + [7, 8, 9], 8, 1, 0),
    "shared-20-chunks-of-8-checkpoint-8": (SHARED + [1, 2, 3], SHARED + [7, 8, 9], 8, 1, 8),
    "repeat-8-after-a-4-token-reply": (list(range(1, 9)), list(range(1, 9)), 64, 4, 0),
}


# Measured on Modal CPU before the fix (docs/inkling_prefix_reuse.md, both runs), with the fix's cases updated (the
# prompt boundary retained): a full-context layout retains every published prefix; a window or state layout retains a
# request's latest one, its prompt boundary, and multiples of the checkpoint interval; a lookup uses at most the
# prompt's length - 1.
TODAY = {
    ("full", "repeat-9"): 8, ("window", "repeat-9"): 8, ("state", "repeat-9"): 8,
    ("full", "repeat-8"): 6, ("window", "repeat-8"): 6, ("state", "repeat-8"): 6,  # before the fix: 6, 0, 0
    ("full", "shared-20-one-chunk"): 0, ("state", "shared-20-one-chunk"): 0,
    ("full", "shared-20-chunks-of-8"): 16, ("window", "shared-20-chunks-of-8"): 0, ("state", "shared-20-chunks-of-8"): 0,
    ("window", "shared-20-chunks-of-8-checkpoint-8"): 16, ("state", "shared-20-chunks-of-8-checkpoint-8"): 16,
    ("window", "repeat-8-after-a-4-token-reply"): 6, ("state", "repeat-8-after-a-4-token-reply"): 6,  # before: 0, 0
}


@pytest.mark.parametrize("kind", ["full", "window", "state"])
@pytest.mark.parametrize("case", list(CASES))
def test_where_reuse_happens_today(kind, case):
    if (kind, case) not in TODAY:
        pytest.skip("not measured")
    first, second, chunk, outputs, checkpoint = CASES[case]
    got = _second_cached(kind, first, second, chunk, outputs, checkpoint)
    assert got == TODAY[(kind, case)], f"[reuse] {kind} {case}: second request cached {got} of {len(second)}"


@pytest.mark.parametrize("kind", ["full", "window", "state"])
@pytest.mark.parametrize("case", ["repeat-8", "repeat-8-after-a-4-token-reply"])
def test_a_repeated_prompt_reuses_all_but_its_last_aligned_block(kind, case):
    """The prompt boundary (the tail split's snapshot below the prompt's end) is retained once the prompt has ended
    (paged_kv.rs prompt_boundaries): a repeat resumes there, before and after a reply."""
    first, second, chunk, outputs, checkpoint = CASES[case]
    assert _second_cached(kind, first, second, chunk, outputs, checkpoint) == 6


@pytest.mark.parametrize("kind", ["window", "state"])
def test_only_the_last_interior_snapshot_is_kept_not_every_chunk_end(kind):
    """Chunk ends inside the prompt still give way to later ones: the shared-prefix case without an interval is
    unchanged (0), so a long prompt pins one boundary, not one snapshot per chunk."""
    first, second, chunk, outputs, checkpoint = CASES["shared-20-chunks-of-8"]
    assert _second_cached(kind, first, second, chunk, outputs, checkpoint) == 0
