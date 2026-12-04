"""Decode turns across attention-DP replicas without mixed steps (CPU, Gloo processes).

Replica 0 holds a 9-token prompt (five 2-token chunks; one output token) and a
1-token request that decodes 19 more tokens; replica 1 holds only such a
decoder, or nothing. Every step records the coordinated phase and each
replica's decode rows and prefill tokens.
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
from resin.backend.decode_turns import DecodeTurns
from resin.backend.distributed import DistributedEngine, DistributedWorker
from resin.backend.topology import ParallelGroups, ParallelismCapabilities


class PhaseRunner:
    """Records the coordinated phase and this replica's rows per step."""

    runner_config = RunnerConfig(
        cache_layout=CacheLayout(parent_capacity=64, groups=[CacheGroupLayout(2)]),
        max_batch_tokens=4,
        prefill_chunk_size=2,
        continuation_prefill=True,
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
        steps = [None] * self.groups.domain.size
        dist.all_gather_object(steps, context.step_id, group=self.groups.domain.handle)
        assert all(step == steps[0] for step in steps)
        local = "idle" if plan is None else str(plan.phase).rsplit(".", 1)[-1].lower()
        decode = plan.num_sequences if local == "decode" else 0
        tokens = 0 if plan is None else len(plan.token_ids)
        self.steps.append(
            {
                "phase": str(context.phase).rsplit(".", 1)[-1].lower()[0],
                "decode_rows": decode,
                "prefill_tokens": tokens - decode,
            }
        )
        if plan is None:
            return None
        return forward_output(
            [int(plan.token_ids[int(end) - 1]) + 1 for end in plan.token_indptr[1:]]
        )


class TightRunner(PhaseRunner):
    """One token per page and 8 pages: a decoder growing beside a mid-prefill prompt runs out of pages."""

    runner_config = RunnerConfig(
        cache_layout=CacheLayout(parent_capacity=8, groups=[CacheGroupLayout(1)]),
        max_batch_tokens=4,
        prefill_chunk_size=2,
        continuation_prefill=True,
    )


def _serve(groups, turns, *, peer_decodes=True):
    runner = PhaseRunner(groups)
    engine = DistributedEngine(
        DistributedWorker(runner, groups),
        scheduler_config=SchedulerConfig(),
        decode_turns=turns,
    )
    assert engine.decode_turns == (turns or DecodeTurns())
    replica = groups.drivers.local_rank
    requests = []
    if replica == 0 or peer_decodes:
        requests.append(
            engine.submit([10], sampling_params=SamplingParams(max_output_tokens=20))
        )
    if replica == 0:
        requests.append(
            engine.submit(
                list(range(20, 29)), sampling_params=SamplingParams(max_output_tokens=1)
            )
        )
    count = 0
    while engine.has_work():
        engine.step(allow_overlap=False)
        count += 1
        assert count < 120
    results = [request.take_result() for request in requests]
    engine.close()
    return {"steps": runner.steps, "results": results}


def _serve_tight(groups, turns):
    """Replica 0: a 1-token request decoding 7 more tokens beside a 6-token prompt (three chunks) in 8 pages, so
    decoding beside the prompt forces a retraction; replica 1 decodes its own 1-token request."""
    runner = TightRunner(groups)
    engine = DistributedEngine(
        DistributedWorker(runner, groups),
        context_length=8,
        scheduler_config=SchedulerConfig(schedule_conservativeness=0.0),
        decode_turns=turns,
    )
    replica = groups.drivers.local_rank
    requests = [engine.submit([10], sampling_params=SamplingParams(max_output_tokens=8))]
    if replica == 0:
        requests.append(
            engine.submit(
                list(range(20, 26)), sampling_params=SamplingParams(max_output_tokens=1)
            )
        )
    count = 0
    while engine.has_work():
        engine.step(allow_overlap=False)
        count += 1
        assert count < 200
    results = [request.take_result() for request in requests]
    engine.close()
    return {"steps": runner.steps, "results": results}


TIGHT = {
    "tight_default": None,
    "tight_k4": DecodeTurns(decode_steps_per_prefill=4, decode_on_prefilling_ranks=True),
}

CASES = {
    "default": (None, True),
    "k1": (DecodeTurns(), True),
    "k2": (DecodeTurns(decode_steps_per_prefill=2, decode_on_prefilling_ranks=True), True),
    "k4": (DecodeTurns(decode_steps_per_prefill=4, decode_on_prefilling_ranks=True), True),
    "own_k1": (DecodeTurns(decode_on_prefilling_ranks=True), True),
    "alone_default": (None, False),
    "alone_own_k1": (DecodeTurns(decode_on_prefilling_ranks=True), False),
}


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
        for name, (turns, peer) in CASES.items():
            records[name] = _serve(groups, turns, peer_decodes=peer)
            dist.barrier()
        for name, turns in TIGHT.items():
            records[name] = _serve_tight(groups, turns)
            dist.barrier()
    finally:
        groups.close()
        dist.destroy_process_group()
    Path(directory, f"{rank}.json").write_text(json.dumps(records))


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="Gloo is required"
)
def test_decode_turns_order_steps_and_keep_every_output(tmp_path):
    process = mp.start_processes(
        _process,
        args=(f"file://{tmp_path / 'rendezvous'}", str(tmp_path)),
        nprocs=2,
        join=False,
        start_method="spawn",
    )
    deadline = time.monotonic() + 150
    try:
        while not process.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail(
                    "decode-turns processes did not finish in 150 seconds"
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
    decoded = [list(range(11, 31))]
    for name in CASES:
        # Step order changes; outputs do not (the test runner is deterministic).
        assert first[name]["results"] == decoded + [[29]], name
        assert second[name]["results"] == (decoded if CASES[name][1] else []), name
        # Both replicas ran the same phase in every step.
        phases = "".join(s["phase"] for s in first[name]["steps"])
        assert phases == "".join(s["phase"] for s in second[name]["steps"]), name

    def phases(name):
        return "".join(s["phase"] for s in first[name]["steps"])

    def own_decode(name):
        return [s["decode_rows"] for s in first[name]["steps"]]

    # Default and explicit k = 1: one DECODE step after each PREFILL step while
    # replica 0 prefills (step 1 prefills both short prompts and chunk 1), and
    # replica 0's decoder waits for its whole prompt (steps 1-9).
    for name in ("default", "k1"):
        assert phases(name).startswith("pdpdpdpdpd"), phases(name)
        assert own_decode(name)[:9] == [0] * 9, own_decode(name)
        assert own_decode(name)[9] == 1
    # k = 2 and k = 4 with prefilling replicas decoding: k DECODE steps per
    # PREFILL step, and replica 0's decoder runs in every DECODE step.
    assert phases("k2").startswith("pddpddpddpddpd"), phases("k2")
    assert phases("k4").startswith("pddddpddddpddddpddddpd"), phases("k4")
    for name in ("k2", "k4", "own_k1"):
        steps = first[name]["steps"][1:]
        assert all(
            s["decode_rows"] == (1 if s["phase"] == "d" else 0) for s in steps
        ), (name, steps)
    assert phases("own_k1").startswith("pdpdpdpdpd"), phases("own_k1")
    # Replica 0 alone: before, its decoder waits through every chunk (five
    # PREFILL steps in a row); with its decoders in DECODE steps, they alternate.
    assert phases("alone_default").startswith("pppppd"), phases("alone_default")
    assert own_decode("alone_default")[:5] == [0] * 5
    assert phases("alone_own_k1").startswith("pdpdpdpdpd"), phases("alone_own_k1")
    assert own_decode("alone_own_k1")[1:9:2] == [1, 1, 1, 1]
    # Under page pressure (a retraction may replay either request), every output is still complete and right,
    # and both replicas still agree on every step's phase.
    for name in TIGHT:
        assert first[name]["results"] == [list(range(11, 19)), [26]], name
        assert second[name]["results"] == [list(range(11, 19))], name
        assert "".join(s["phase"] for s in first[name]["steps"]) == "".join(
            s["phase"] for s in second[name]["steps"]
        ), name
