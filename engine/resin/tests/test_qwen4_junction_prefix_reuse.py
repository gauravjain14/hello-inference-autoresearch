"""End-to-end Rust Engine tests for junction-exact 128-tok prefix reuse on hybrid STATE layouts.

Covers:
  - Decoupling prefix match alignment (128 tok) from STATE_BLOCK_TOKENS (4096 tok) via
    ``RESIN_DECOUPLE_STATE_ALIGNMENT=1`` + ``state_tracking_interval=128`` +
    ``prefix_cache_checkpoint_interval=65536``, with read-back on ``Engine``.
  - Prompt of length L resubmitted with a suffix restores ``floor((L - 1) / 128) * 128``
    (both with tail-split <= 128 tokens and single-step ``interior_prefill_checkpoints=True``).
  - Two prompts diverging at S share ``floor(S / 128) * 128`` via ``observe_prompt``.
  - Decode phase keeps 4096-token checkpoint cadence (zero slabs reserved at 128..3968)
    and leaves state slabs per conversation unchanged (1 retained slab per boundary).
  - Capacity eviction on prefill state checkpoint reservation & restore, plus export of
    ``state_checkpoints_skipped_capacity`` in ``metrics_snapshot()`` and Prometheus text.
  - Strict validation: invalid ``RESIN_DECOUPLE_STATE_ALIGNMENT`` raises an error.
"""

from __future__ import annotations

import numpy as np
import pytest

from resin import (
    BatchPhase,
    CacheGroupFamily,
    CacheGroupLayout,
    CacheLayout,
    Engine,
    ForwardOutput,
    RunnerConfig,
    SamplingParams,
    SchedulerConfig,
)


class _HybridStateRunner:
    """Minimal CPU runner honoring both endpoint and interior state checkpoint receipts."""

    def __init__(
        self,
        layout: CacheLayout,
        *,
        interior_prefill_checkpoints: bool = False,
        max_accepted_per_step: int = 1,
    ) -> None:
        self.runner_config = RunnerConfig(
            cache_layout=layout,
            continuation_prefill=True,
            max_accepted_per_step=max_accepted_per_step,
            interior_prefill_checkpoints=interior_prefill_checkpoints,
        )
        self.interior_prefill_checkpoints = interior_prefill_checkpoints
        self.prefill_steps: list[list[int]] = []
        self.decode_checkpoint_tokens: list[int] = []

    def bind_resources(self, binding) -> None:
        self._binding = binding

    def forward(self, plan) -> ForwardOutput:
        counts = np.diff(plan.token_indptr)
        if plan.phase == BatchPhase.PREFILL:
            self.prefill_steps.append([int(c) for c in counts])
        out_tokens = []
        for row in range(plan.num_sequences):
            s = int(plan.token_indptr[row])
            e = int(plan.token_indptr[row + 1])
            out_tokens.append(int(plan.token_ids[e - 1]) + 1 if e > s else 1)
        receipts: list[int] = []
        for group in plan.cache_groups:
            if group.state is None:
                continue
            for res_id, row, prefix_len, _slab, _slot in group.state.checkpoint_slots:
                row_i = int(row)
                ctx = int(plan.context_lengths[row_i])
                end = ctx + int(counts[row_i])
                if plan.phase == BatchPhase.DECODE:
                    self.decode_checkpoint_tokens.append(int(prefix_len))
                if end == int(prefix_len) or (
                    self.interior_prefill_checkpoints
                    and plan.phase == BatchPhase.PREFILL
                    and ctx < int(prefix_len) <= end
                ):
                    receipts.append(int(res_id))
        return ForwardOutput(
            token_ids=np.asarray(out_tokens, dtype=np.uint32),
            token_indptr=np.arange(plan.num_sequences + 1, dtype=np.uint32),
            state_checkpoints=receipts,
        )

    def release(self, sequence_ids) -> None:
        pass


def _qwen4_like_layout(parent_capacity: int = 32) -> CacheLayout:
    return CacheLayout(
        parent_capacity=parent_capacity,
        groups=[
            CacheGroupLayout(128, blocks_per_slab=8),
            CacheGroupLayout(4096, blocks_per_slab=1, family=CacheGroupFamily.STATE),
            CacheGroupLayout(128, blocks_per_slab=8),
        ],
    )


def _drain(engine: Engine) -> None:
    for _ in range(10_000):
        if not engine.has_work():
            return
        engine.step()
    raise AssertionError("engine did not drain")


@pytest.mark.parametrize("interior", [False, True])
def test_decoupled_128_prefix_reuse_and_4096_decode_cadence(monkeypatch, interior: bool):
    monkeypatch.setenv("RESIN_DECOUPLE_STATE_ALIGNMENT", "1")
    runner = _HybridStateRunner(
        _qwen4_like_layout(32),
        interior_prefill_checkpoints=interior,
        max_accepted_per_step=3,
    )
    with Engine(
        runner,
        max_running_requests=4,
        context_length=8192,
        prefix_cache=True,
        state_tracking_interval=128,
        prefix_cache_checkpoint_interval=65536,
        scheduler_config=SchedulerConfig(max_batch_tokens=4096, prefill_chunk_size=4096),
        enable_overlap=False,
        enable_metrics=True,
    ) as engine:
        # Engine read-back confirms 128 prefix alignment, 4096 decode cadence, 65536 interval.
        assert engine.prefix_alignment == 128
        assert engine.decode_checkpoint_alignment == 4096
        assert engine.prefix_cache_checkpoint_interval == 65536
        assert runner.runner_config.interior_prefill_checkpoints is interior

        # 1. Prompt of length L=600 resubmitted with a suffix restores floor((600-1)/128)*128 = 512.
        prompt1 = list(range(1, 601))
        req1 = engine.submit(prompt1, sampling_params=SamplingParams(max_output_tokens=6))
        _drain(engine)
        assert req1.done and req1.cached_tokens == 0
        if interior:
            assert runner.prefill_steps == [[600]]
        else:
            assert runner.prefill_steps == [[512], [88]]
            assert runner.prefill_steps[-1][0] <= 128
        # Decode produced tokens 601..606 (crosses no 4096 boundary) -> zero decode checkpoints.
        assert runner.decode_checkpoint_tokens == []

        snap = engine.metrics_snapshot()
        assert snap is not None
        prefix_m = snap.cache["prefix"]
        assert prefix_m["state_checkpoints_published"] >= 1
        assert prefix_m["state_checkpoints_dropped_ring"] == 0
        assert prefix_m["state_checkpoints_dropped_window"] == 0
        assert prefix_m["state_checkpoints_skipped_capacity"] == 0
        # State slabs per conversation unchanged (1 retained slab for the prompt boundary).
        assert snap.cache["groups"][1]["occupied_slabs"] == 1

        runner.prefill_steps.clear()
        turn2 = prompt1 + list(range(10_000, 10_100))
        req2 = engine.submit(turn2, sampling_params=SamplingParams(max_output_tokens=2))
        _drain(engine)
        assert req2.done and req2.cached_tokens == 512
        if interior:
            assert runner.prefill_steps == [[188]]
        else:
            assert runner.prefill_steps == [[128], [60]]

        # 2. Shared prefix junction at S=300 -> floor(300/128)*128 = 256.
        engine.clear_prefix_cache()
        shared = list(range(50_000, 50_300))
        for offset in (60_000, 70_000):
            req = engine.submit(
                shared + list(range(offset, offset + 200)),
                sampling_params=SamplingParams(max_output_tokens=1),
            )
            _drain(engine)
            assert req.done
        req_c = engine.submit(
            shared + list(range(80_000, 80_200)),
            sampling_params=SamplingParams(max_output_tokens=1),
        )
        _drain(engine)
        assert req_c.done and req_c.cached_tokens == 256


def test_default_flag_preserves_4096_and_invalid_env_errors(monkeypatch):
    monkeypatch.delenv("RESIN_DECOUPLE_STATE_ALIGNMENT", raising=False)
    runner = _HybridStateRunner(_qwen4_like_layout(16))
    with Engine(
        runner,
        max_running_requests=2,
        context_length=8192,
        prefix_cache=True,
        state_tracking_interval=128,
        prefix_cache_checkpoint_interval=65536,
        enable_overlap=False,
    ) as engine:
        assert engine.prefix_alignment == 4096
        assert engine.decode_checkpoint_alignment == 4096

    monkeypatch.setenv("RESIN_DECOUPLE_STATE_ALIGNMENT", "invalid")
    with pytest.raises(ValueError, match="RESIN_DECOUPLE_STATE_ALIGNMENT"):
        Engine(
            runner,
            max_running_requests=2,
            context_length=8192,
            prefix_cache=True,
            state_tracking_interval=128,
            enable_overlap=False,
        )


def test_capacity_skip_counter_and_prometheus_export(monkeypatch):
    monkeypatch.setenv("RESIN_DECOUPLE_STATE_ALIGNMENT", "1")
    # 2 slabs total: 1 history slab + 1 live state slab for the single active request,
    # leaving 0 slabs for its state checkpoint -> must skip cleanly and increment counter.
    layout = CacheLayout(
        parent_capacity=2,
        groups=[
            CacheGroupLayout(128, blocks_per_slab=8),
            CacheGroupLayout(4096, blocks_per_slab=1, family=CacheGroupFamily.STATE),
        ],
    )
    runner = _HybridStateRunner(layout, interior_prefill_checkpoints=True)
    with Engine(
        runner,
        max_running_requests=2,
        context_length=2048,
        prefix_cache=True,
        state_tracking_interval=128,
        prefix_cache_checkpoint_interval=65536,
        scheduler_config=SchedulerConfig(max_batch_tokens=2048, prefill_chunk_size=2048),
        enable_overlap=False,
        enable_metrics=True,
    ) as engine:
        req = engine.submit(list(range(1, 300)), sampling_params=SamplingParams(max_output_tokens=1))
        _drain(engine)
        assert req.done
        snap = engine.metrics_snapshot()
        assert snap is not None
        assert snap.cache["prefix"]["state_checkpoints_skipped_capacity"] >= 1
        wire = engine._metrics_prometheus_protobuf(model_name="qwen4", rank=0, attn_dp_rank=0)
        assert wire is not None
        assert b"resin:prefix_cache_state_checkpoints_skipped_capacity_total" in wire


def test_lru_eviction_during_prefill_checkpoint_and_restore(monkeypatch):
    monkeypatch.setenv("RESIN_DECOUPLE_STATE_ALIGNMENT", "1")
    # 4 slabs total with 1 block/slab on history and state: each 128-tok cached prefix holds
    # 2 slabs (1 history + 1 state). A second independent prompt needs 2 live slabs + 1 checkpoint
    # slab (3 slabs), forcing LRU eviction of the first cached prefix instead of skipping.
    layout = CacheLayout(
        parent_capacity=4,
        groups=[
            CacheGroupLayout(128, blocks_per_slab=1),
            CacheGroupLayout(4096, blocks_per_slab=1, family=CacheGroupFamily.STATE),
        ],
    )
    runner = _HybridStateRunner(layout, interior_prefill_checkpoints=True)
    with Engine(
        runner,
        max_running_requests=2,
        context_length=1024,
        prefix_cache=True,
        state_tracking_interval=128,
        prefix_cache_checkpoint_interval=65536,
        scheduler_config=SchedulerConfig(max_batch_tokens=1024, prefill_chunk_size=1024),
        enable_overlap=False,
        enable_metrics=True,
    ) as engine:
        req1 = engine.submit(list(range(1, 129)), sampling_params=SamplingParams(max_output_tokens=1))
        _drain(engine)
        assert req1.done
        snap1 = engine.metrics_snapshot()
        assert snap1 is not None and snap1.cache["prefix"]["entries"] == 1

        req2 = engine.submit(list(range(1001, 1129)), sampling_params=SamplingParams(max_output_tokens=1))
        _drain(engine)
        assert req2.done
        snap2 = engine.metrics_snapshot()
        assert snap2 is not None
        assert snap2.cache["prefix"]["evictions"] >= 1
        assert snap2.cache["prefix"]["state_checkpoints_skipped_capacity"] == 0

    # 6 slabs total: publish two 128-tok prefixes (4 slabs), pin 2 slabs with an active blocker
    # (free_slabs == 0), then submit a follow-up matching the second prefix so restore_from_cache
    # must evict the older LRU prefix without evicting the matched entry.
    layout_restore = CacheLayout(
        parent_capacity=6,
        groups=[
            CacheGroupLayout(128, blocks_per_slab=1),
            CacheGroupLayout(4096, blocks_per_slab=1, family=CacheGroupFamily.STATE),
        ],
    )
    runner_r = _HybridStateRunner(layout_restore, interior_prefill_checkpoints=True)
    with Engine(
        runner_r,
        max_running_requests=4,
        context_length=1024,
        prefix_cache=True,
        state_tracking_interval=128,
        prefix_cache_checkpoint_interval=65536,
        scheduler_config=SchedulerConfig(max_batch_tokens=1024, prefill_chunk_size=1024),
        enable_overlap=False,
        enable_metrics=True,
    ) as engine:
        for base in (1, 1001):
            req = engine.submit(
                list(range(base, base + 128)),
                sampling_params=SamplingParams(max_output_tokens=1),
            )
            _drain(engine)
            assert req.done
        blocker = engine.submit(
            list(range(2001, 2050)),
            sampling_params=SamplingParams(max_output_tokens=10),
        )
        engine.step()  # Prefill blocker: consumes remaining 2 slabs (free_slabs == 0).
        snap_before = engine.metrics_snapshot()
        assert snap_before is not None
        assert snap_before.cache["free_slabs"] == 0
        assert snap_before.cache["prefix"]["entries"] == 2

        followup = engine.submit(
            list(range(1001, 1129)) + list(range(3001, 3020)),
            sampling_params=SamplingParams(max_output_tokens=1),
        )
        _drain(engine)
        assert blocker.done and followup.done
        assert followup.cached_tokens == 128
