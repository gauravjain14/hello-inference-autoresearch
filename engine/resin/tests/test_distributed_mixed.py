"""Coordinated MIXED steps across attention-DP replicas (CPU, Gloo processes)."""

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
    BatchPhase,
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

PHASES = {BatchPhase.PREFILL: "P", BatchPhase.DECODE: "D", BatchPhase.MIXED: "M"}


class MixedRunner:
    """Records each coordinated step; one variable-size expert exchange per step."""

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
        groups = self.groups
        local = (0, 0, 0)
        if plan is not None:
            decode, rows = plan.num_decode_rows, plan.num_sequences
            first = (
                int(plan.token_indptr[decode + 1] - plan.token_indptr[decode])
                if decode < rows
                else 0
            )
            local = (decode, rows - decode, first)
        if context.phase == BatchPhase.MIXED:
            # Every replica sees every replica's rows, its own included.
            assert context.mixed_rows[groups.drivers.local_rank] == local
            assert context.max_decode_rows == max(r[0] for r in context.mixed_rows)
            assert context.max_prefill_rows == max(r[1] for r in context.mixed_rows)
        else:
            assert context.mixed_rows == ()
            assert plan is None or plan.phase == context.phase
        # The step every replica entered, and its sizes, are the same everywhere.
        record = (context.step_id, PHASES[context.phase], context.mixed_rows)
        records = [None] * groups.domain.size
        dist.all_gather_object(records, record, group=groups.domain.handle)
        assert all(item == records[0] for item in records)
        # A real variable-size exchange, including replicas without rows.
        tokens = [] if plan is None else [int(token) for token in plan.token_ids]
        counts = torch.tensor(
            [
                sum(t % groups.ep.size == e for t in tokens)
                for e in range(groups.ep.size)
            ]
        )
        received = torch.empty_like(counts)
        dist.all_to_all_single(received, counts, group=groups.ep.handle)
        self.steps.append(
            {
                "step": context.step_id,
                "phase": PHASES[context.phase],
                "plan": None if plan is None else PHASES[plan.phase],
                "local": list(local),
                "received": int(received.sum()),
            }
        )
        if plan is None:
            return None
        return forward_output(
            [int(plan.token_ids[int(end) - 1]) + 1 for end in plan.token_indptr[1:]]
        )


def _serve(groups, mixed_steps):
    """Replica 0 decodes A, then prefills B (7 tokens, 4 chunks) beside it;
    replica 1 decodes C throughout. Returns each replica's steps and results."""
    runner = MixedRunner(groups)
    worker = DistributedWorker(runner, groups)
    engine = DistributedEngine(
        worker, scheduler_config=SchedulerConfig(mixed_steps=mixed_steps)
    )
    replica = groups.drivers.local_rank
    params = SamplingParams(max_output_tokens=8)
    requests = [
        engine.submit([10 + replica], sampling_params=params),
    ]
    steps, tokens = 0, {}
    while engine.has_work():
        if replica == 0 and steps == 2:
            requests.append(
                engine.submit(
                    list(range(20, 27)),
                    sampling_params=SamplingParams(max_output_tokens=1),
                )
            )
        for event in engine.step(allow_overlap=False):
            tokens[event.request_id] = tokens.get(event.request_id, 0) + 1
        steps += 1
        assert steps < 40
    results = [request.take_result() for request in requests]
    engine.close()
    return {"steps": runner.steps, "results": results, "count": steps}


def _mismatch(groups):
    runner = MixedRunner(groups)
    worker = DistributedWorker(runner, groups)
    config = SchedulerConfig(mixed_steps=groups.drivers.local_rank == 0)
    with pytest.raises(DistributedExecutionError, match="mixed_steps must agree"):
        DistributedEngine(worker, scheduler_config=config)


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
        records["mixed"] = _serve(groups, True)
        dist.barrier()
        records["alternating"] = _serve(groups, False)
        dist.barrier()
        _mismatch(groups)
        dist.barrier()
    finally:
        groups.close()
        dist.destroy_process_group()
    Path(directory, f"{rank}.json").write_text(json.dumps(records))


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is required"
)
def test_mixed_steps_advance_every_replicas_decoders_beside_any_prefill(tmp_path):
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
                    "mixed-step processes did not finish in 100 seconds"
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
    for name in ("mixed", "alternating"):
        # Both replicas entered the same coordinated steps.
        assert [(s["step"], s["phase"]) for s in first[name]["steps"]] == [
            (s["step"], s["phase"]) for s in second[name]["steps"]
        ]
        assert first[name]["results"] == [list(range(11, 19)), [27]]
        assert second[name]["results"] == [list(range(12, 20))]

    mixed = list(zip(first["mixed"]["steps"], second["mixed"]["steps"], strict=True))
    # While replica 0 prefills B, every step is MIXED: replica 0 runs A's decode
    # row beside B's chunk (a MIXED plan) and replica 1 runs C (a DECODE plan).
    prompt_steps = [(a, b) for a, b in mixed if a["phase"] == "M"]
    assert len(prompt_steps) >= 4  # B's 7 tokens in chunks of at most 2
    assert sum(a["local"][2] for a, _ in prompt_steps) == 7
    assert all(a["plan"] == "M" and a["local"][:2] == [1, 1] for a, _ in prompt_steps)
    assert all(b["plan"] == "D" and b["local"] == [1, 0, 0] for _, b in prompt_steps)
    # No replica ever idles while it has work: C's prefill and 7 decode steps
    # are the domain's 8 steps, and B adds none.
    assert len(mixed) == second["mixed"]["count"] == 8
    assert all(b["plan"] is not None for _, b in mixed)

    alternating = list(
        zip(first["alternating"]["steps"], second["alternating"]["steps"], strict=True)
    )
    # Without mixed steps the domain alternates: C idles in every PREFILL step.
    assert {a["phase"] for a, _ in alternating} == {"P", "D"}
    idle = [b for a, b in alternating if a["phase"] == "P" and b["plan"] is None]
    assert len(idle) >= 4
    assert second["mixed"]["count"] < second["alternating"]["count"]
