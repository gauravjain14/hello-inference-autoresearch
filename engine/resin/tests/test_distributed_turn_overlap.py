"""Decode steps prepared ahead while prompts wait (DecodeTurns.overlap_while_prefilling; CPU, Gloo processes).

One reply runs while prompts of several chunks arrive. With the switch and without it, every output is the same, at most
k DECODE steps run between two PREFILL steps, and every prompt finishes; with it, the DECODE steps between prompt steps
are enqueued ahead of their predecessor's commit, without it none is.
"""

from __future__ import annotations

import json
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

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

K = 4
OFF = DecodeTurns(K, True)
ON = DecodeTurns(K, True, True)
PARENTS = 64


class CpuCompletion:
    def __init__(self, output, feedback):
        self.output, self.feedback = output, feedback

    def result(self):
        return self.output


class Runner:
    """Counts up by one per token. A step emits one token per row when it runs alone and two when it is enqueued, so
    outputs do not depend on how steps are launched; `steps` records (phase, enqueued ahead, prompt tokens)."""

    runner_config = RunnerConfig(
        cache_layout=CacheLayout(parent_capacity=PARENTS, groups=[CacheGroupLayout(128)]),
        max_accepted_per_step=3,
        max_batch_tokens=8,
        prefill_chunk_size=2,
        continuation_prefill=True,
    )
    parallelism_capabilities = ParallelismCapabilities(
        cp=True, ep=True, expert_tp=True, attn_dp=True
    )

    def __init__(self, groups):
        self.groups, self.steps = groups, []

    def bind_resources(self, binding):
        pass

    def release(self, ids):
        pass

    def _join(self, plan, context, asynchronous):
        codes = [None] * self.groups.domain.size
        dist.all_gather_object(
            codes, (context.step_id, asynchronous), group=self.groups.domain.handle
        )
        assert all(code == codes[0] for code in codes)
        phase = str(context.phase).rsplit(".", 1)[-1].lower()[0]
        tokens = 0 if plan is None or phase != "p" else len(plan.token_ids)
        self.steps.append((phase, asynchronous, tokens))

    def forward_distributed(self, plan, context, *, prepared=None):
        self._join(plan, context, False)
        if plan is None:
            return None
        return forward_output(
            [[int(plan.token_ids[int(end) - 1]) + 1] for end in plan.token_indptr[1:]]
        )

    def enqueue_distributed(self, plan, context, *, feedback=None):
        self._join(plan, context, True)
        if plan is None:
            tokens, positions = [], []
        else:
            tokens = plan.token_ids.tolist() if feedback is None else feedback.tokens
            positions = plan.positions.tolist() if feedback is None else feedback.positions
        rows = [[token + 1, token + 2] for token in tokens]
        return CpuCompletion(
            forward_output(rows),
            SimpleNamespace(
                tokens=[row[-1] for row in rows],
                positions=[p + len(r) for p, r in zip(positions, rows, strict=True)],
            ),
        )


def _params(limit, stop=()):
    return SamplingParams(max_output_tokens=limit, stop_token_ids=list(stop))


def _serve(groups, turns, scenario):
    runner = Runner(groups)
    worker = DistributedWorker(runner, groups)
    if not groups.is_driver:
        worker.serve()
        return {"steps": runner.steps, "results": {}, "tokens": {}}
    engine = DistributedEngine(
        worker, scheduler_config=SchedulerConfig(), decode_turns=turns, max_running_requests=8
    )
    replica = groups.attn_dp.local_rank
    live, events = {}, {}

    def submit(name, tokens, limit, stop=()):
        live[name] = engine.submit(tokens, sampling_params=_params(limit, stop))
        events[live[name].request_id] = (name, [])

    def step():
        for event in engine.step():
            events[event.request_id][1].append(event.token_id)

    submit("reply", [100 * (replica + 1)], 90)
    for _ in range(6):
        step()
    if replica == 0:
        submit("prompt_a", list(range(1000, 1009)), 3)  # five prompt steps
        submit("prompt_b", list(range(2000, 2007)), 30)
    for _ in range(4):
        step()
    if scenario == "stop" and replica == 0:
        submit("stops", [5000] * 3, 40, stop=[5012])
    if scenario == "cancel":
        for _ in range(3):  # every driver takes the same steps
            step()
        if replica == 0:
            engine.cancel(live["prompt_b"])
    if scenario == "late":
        for _ in range(9):
            step()
        if replica == 0:
            submit("prompt_c", list(range(3000, 3011)), 5)
    count = 0
    while engine.has_work():
        step()
        count += 1
        assert count < 400
    results = {
        name: ("cancelled" if lease.cancelled else lease.take_result())
        for name, lease in live.items()
    }
    stats, free = engine.local.overlap_stats, engine.local.cache_free_parent_count
    engine.close()
    tokens = {name: ids for name, ids in events.values()}
    assert all(results[n] == "cancelled" or results[n] == tokens[n] for n in results), (results, tokens)
    return {"steps": runner.steps, "results": results, "tokens": tokens, "stats": stats, "free": free}


LAYOUTS = {
    "dp1_cp4": Parallelism(world_size=4, attn_dp=1, cp=4, ep=4),
    "dp2_cp2": Parallelism(world_size=4, attn_dp=2, cp=2, ep=2),
}
SCENARIOS = ("plain", "stop", "cancel", "late")


def _process(rank, rendezvous, directory):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=60)
    )
    records = {}
    for layout, topology in LAYOUTS.items():
        groups = ParallelGroups.create(topology, distributed=dist, device_backend="gloo")
        for scenario in SCENARIOS:
            for name, turns in (("off", OFF), ("on", ON)):
                records[f"{layout}/{scenario}/{name}"] = _serve(groups, turns, scenario)
                dist.barrier()
    Path(directory, f"{rank}.json").write_text(json.dumps(records))
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("turn_overlap")
    process = mp.start_processes(
        _process,
        args=(f"file://{tmp_path / 'rendezvous'}", str(tmp_path)),
        nprocs=4,
        join=False,
        start_method="spawn",
    )
    deadline = time.monotonic() + 240
    try:
        while not process.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("turn-overlap processes did not finish in 240 seconds")
    finally:
        for child in process.processes:
            if child.is_alive():
                child.terminate()
        for child in process.processes:
            child.join(timeout=5)
    return [json.loads((tmp_path / f"{rank}.json").read_text()) for rank in range(4)]


CASES = [f"{layout}/{scenario}" for layout in LAYOUTS for scenario in SCENARIOS]


@pytest.mark.parametrize("case", CASES)
def test_outputs_are_the_same_with_and_without_the_switch(records, case):
    for rank in range(4):
        off, on = records[rank][f"{case}/off"], records[rank][f"{case}/on"]
        assert off["results"].keys() == on["results"].keys()
        for name, result in off["results"].items():
            if name == "prompt_b" and case.endswith("cancel"):
                continue  # how far it got depends on timing
            assert result == on["results"][name], (rank, name)
        if "free" in on:
            assert on["free"] == off["free"]  # no page leaks either way
    driver = records[0][f"{case}/on"]["results"]
    assert driver["reply"] == list(range(101, 191))
    assert driver["prompt_a"] == [1009, 1010, 1011]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("switch", ["off", "on"])
def test_prompts_are_never_starved(records, case, switch):
    phases = "".join(phase for phase, _, _ in records[0][f"{case}/{switch}"]["steps"])
    assert phases == "".join(p for p, _, _ in records[3][f"{case}/{switch}"]["steps"])  # every rank, the same steps
    first, last = phases.index("p", 2), phases.rindex("p")
    # While prompts wait, at most K launches of replies pass between two prompt steps.
    assert all(len(run) <= K for run in phases[first : last + 1].split("p")), phases


@pytest.mark.parametrize("case", CASES)
def test_only_the_switch_prepares_decode_steps_ahead_between_prompts(records, case):
    def ahead(switch):
        steps = records[0][f"{case}/{switch}"]["steps"]
        prompts = [i for i, (phase, _, tokens) in enumerate(steps) if phase == "p" and tokens and i > 6]
        inside = [steps[i] for i in range(prompts[0], prompts[-1]) if steps[i][0] == "d"]
        return sum(asynchronous for _, asynchronous, _ in inside), len(inside)

    (off, off_all), (on, on_all) = ahead("off"), ahead("on")
    assert off_all and on_all
    assert off == 0
    assert on > 0.5 * on_all
