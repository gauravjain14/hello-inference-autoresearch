"""The prefill budget while decoding across attention-DP replicas (CPU, Gloo processes).

``SchedulerConfig.prefill_budget_while_decoding`` caps each replica's prefill
tokens while any replica of the step has running decoders; the trigger comes
from the phase vote that every driver already holds before its local step.
"""

from __future__ import annotations

import json
import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from output_helpers import forward_output

from resin import (
    CacheGroupLayout,
    CacheLayout,
    Parallelism,
    RunnerConfig,
    SamplingParams,
    SchedulerConfig,
)
from resin.backend.distributed import (
    DistributedEngine,
    DistributedExecutionError,
    DistributedWorker,
)
from resin.backend.topology import ParallelGroups, ParallelismCapabilities


class RecordingRunner:
    """Records each replica's decode rows and prefill tokens per coordinated step."""

    runner_config = RunnerConfig(
        cache_layout=CacheLayout(parent_capacity=64, groups=[CacheGroupLayout(2)]),
        max_batch_tokens=4,
        prefill_chunk_size=2,
        continuation_prefill=True,
        mixed_steps=True,
    )
    parallelism_capabilities = ParallelismCapabilities(attn_dp=True, ep=True)

    def __init__(self, groups):
        self.groups = groups
        self.steps = []

    def bind_resources(self, binding):
        pass

    def release(self, ids):
        pass

    def forward_distributed(self, plan, context, *, prepared=None):
        decode = 0 if plan is None else plan.num_decode_rows
        tokens = 0 if plan is None else len(plan.token_ids)
        # Both replicas entered the same step.
        steps = [None] * self.groups.domain.size
        dist.all_gather_object(steps, context.step_id, group=self.groups.domain.handle)
        assert all(step == steps[0] for step in steps)
        self.steps.append(
            {
                "step": context.step_id,
                "decode_rows": decode,
                "prefill_tokens": tokens - decode,
            }
        )
        if plan is None:
            return None
        return forward_output(
            [int(plan.token_ids[int(end) - 1]) + 1 for end in plan.token_indptr[1:]]
        )


def _serve(groups, budget):
    """Both replicas prefill a 9-token prompt from step 1; replica 1 also runs
    a short request that decodes in steps 2 and 3 only."""
    runner = RecordingRunner(groups)
    engine = DistributedEngine(
        DistributedWorker(runner, groups),
        scheduler_config=SchedulerConfig(
            mixed_steps=True, prefill_budget_while_decoding=budget
        ),
    )
    replica = groups.drivers.local_rank
    long = engine.submit(
        list(range(20, 29)), sampling_params=SamplingParams(max_output_tokens=1)
    )
    requests = [long]
    if replica == 1:
        requests.append(
            engine.submit([10], sampling_params=SamplingParams(max_output_tokens=3))
        )
    count = 0
    while engine.has_work():
        engine.step(allow_overlap=False)
        count += 1
        assert count < 40
    results = [request.take_result() for request in requests]
    engine.close()
    return {"steps": runner.steps, "results": results}


class _BadDecoderFlag:
    """The local engine, reporting a decoder flag the phase vote cannot carry."""

    def __init__(self, local):
        self._local = local

    @property
    def has_running_decoders(self):
        return 2

    def __getattr__(self, name):
        return getattr(self._local, name)


def _bad_flag(groups):
    """Replica 1 reports a bad flag: every driver fails in the same vote."""
    engine = DistributedEngine(DistributedWorker(RecordingRunner(groups), groups))
    engine.submit([5, 6], sampling_params=SamplingParams(max_output_tokens=2))
    if groups.drivers.local_rank == 1:
        engine._local = _BadDecoderFlag(engine._local)
    with pytest.raises(DistributedExecutionError) as failure:
        engine.step(allow_overlap=False)
    assert engine.poisoned
    with pytest.raises(DistributedExecutionError):
        engine.close()
    return str(failure.value)


def _process(rank, rendezvous, directory):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    groups = ParallelGroups.create(
        Parallelism(world_size=2, attn_dp=2, ep=2),
        device_backend="gloo",
        timeout=timedelta(seconds=20),
    )
    records = {}
    try:
        records["capped"] = _serve(groups, 1)
        dist.barrier()
        records["uncapped"] = _serve(groups, None)
        dist.barrier()
        records["bad_flag"] = _bad_flag(groups)
        dist.barrier()
    finally:
        groups.close()
        dist.destroy_process_group()
    Path(directory, f"{rank}.json").write_text(json.dumps(records))


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is required"
)
def test_the_prefill_budget_applies_on_every_replica_while_any_replica_decodes(
    tmp_path,
):
    process = mp.start_processes(
        _process,
        args=(f"file://{tmp_path / 'rendezvous'}", str(tmp_path)),
        nprocs=2,
        join=False,
        start_method="spawn",
    )
    deadline = time.monotonic() + 100
    try:
        while not process.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail(
                    "prefill-budget processes did not finish in 100 seconds"
                )  # ty: ignore[invalid-argument-type]
    finally:
        for child in process.processes:
            if child.is_alive():
                child.terminate()
        for child in process.processes:
            child.join(timeout=5)
    first, second = (
        json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(2)
    )
    for name in ("capped", "uncapped"):
        assert first[name]["results"] == [[29]]
        assert second[name]["results"] == [[29], [11, 12, 13]]
        assert [s["step"] for s in first[name]["steps"]] == [
            s["step"] for s in second[name]["steps"]
        ]

    def prefill(records):
        return [s["prefill_tokens"] for s in records["steps"]]

    # Replica 1's short request prefills in step 1 (no decoder anywhere yet),
    # then decodes in steps 2 and 3 beside its own long prompt.
    decoding = [s["decode_rows"] for s in second["capped"]["steps"]]
    assert decoding == [0, 1, 1, 0, 0, 0]
    # In exactly those steps both replicas' prefill holds one token: replica 0
    # through the vote (it has no decoder), replica 1 through its own.
    assert prefill(first["capped"]) == [2, 1, 1, 2, 2, 1]
    assert prefill(second["capped"]) == [3, 1, 1, 2, 2, 1]  # step 1: 1 + 2
    # Without a budget the chunk size alone limits every step.
    assert prefill(first["uncapped"]) == [2, 2, 2, 2, 1]
    assert prefill(second["uncapped"]) == [3, 2, 2, 2, 1]
    # A bad flag on replica 1 fails both drivers in the same vote.
    for failure in (first["bad_flag"], second["bad_flag"]):
        assert "rank 1: ValueError: has_running_decoders must be a bool" in failure
        assert "rank 0" not in failure
